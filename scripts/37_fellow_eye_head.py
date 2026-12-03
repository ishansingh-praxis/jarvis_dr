#!/usr/bin/env python3
"""Design A: a fellow-eye grading head on a frozen backbone.

For each image the head sees its own representation and its fellow eye's:
    [z_self, z_fellow, z_self - z_fellow, p_self, p_fellow, fellow_missing]
and predicts the image's grade through a CORAL-style cumulative output (4 binary
P(grade > k) logits), the same ordinal form as the main model.

Protocol:
  * trained on TRAIN pairs only, using both the TTA and the augmented train views
    (a random view per eye per step) plus feature dropout and Gaussian noise
  * the epoch is chosen on VALIDATION by the balanced score 0.6*QWK + 0.4*macro-F1
  * TEST is predicted once, with the chosen weights
Outputs predictions_{val,test}_fellowhead.npz in the format of 04_evaluate's
prediction files, so 33_fellow_eye_decoder.py and 35_seed_comparison.py work on them.

    python scripts/37_fellow_eye_head.py --emb outputs/study/seed1337/embeddings \
        --out outputs/study/seed1337/fellow_head
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score, f1_score

G = np.arange(5)


def fellow_index(pid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(pid)); missing = np.ones(len(pid), bool)
    rows: dict = {}
    for i, p in enumerate(pid):
        rows.setdefault(p, []).append(i)
    for ii in rows.values():
        if len(ii) == 2:
            idx[ii[0]], idx[ii[1]] = ii[1], ii[0]
            missing[ii] = False
    return idx, missing


class FellowHead(nn.Module):
    def __init__(self, dz: int, hidden: int = 256, drop: float = 0.3, feat_drop: float = 0.2):
        super().__init__()
        din = 3 * dz + 2 * 5 + 1
        self.fdrop = nn.Dropout(feat_drop)
        self.net = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, hidden), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(drop))
        self.cum = nn.Linear(hidden, 4)                # logits of P(grade > k), k = 0..3

    def forward(self, zs, zf, ps, pf, miss):
        x = torch.cat([self.fdrop(zs), self.fdrop(zf), zs - zf, ps, pf, miss[:, None]], 1)
        return self.cum(self.net(x))


def class_probs(cum_logits: torch.Tensor) -> torch.Tensor:
    c = torch.sigmoid(cum_logits)
    c, _ = torch.cummin(c, dim=1)                      # enforce monotone P(>0) >= P(>1) >= ...
    ones, zeros = torch.ones_like(c[:, :1]), torch.zeros_like(c[:, :1])
    up = torch.cat([ones, c], 1); lo = torch.cat([c, zeros], 1)
    return (up - lo).clamp_min(1e-6)


def balanced(y, pred):
    return (0.6 * cohen_kappa_score(y, pred, weights="quadratic")
            + 0.4 * f1_score(y, pred, average="macro", labels=G, zero_division=0))


def decode(probs: np.ndarray) -> np.ndarray:
    """rank decoding from the cumulative probabilities (as coral_decode_numpy)."""
    cum = 1.0 - np.cumsum(probs, 1)[:, :4]             # P(grade > k)
    return (cum > 0.5).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--noise", type=float, default=0.1, help="Gaussian noise on standardised features")
    ap.add_argument("--class-power", type=float, default=-0.35, help="sample weight n^power per grade")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out.mkdir(parents=True, exist_ok=True)
    E = {s: np.load(a.emb / f"embeddings_{s}.npz", allow_pickle=True) for s in ("train", "val", "test")}

    mu = E["train"]["z"].mean(0); sd = E["train"]["z"].std(0) + 1e-6
    T = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)

    def split_tensors(s, aug=False):
        e = E[s]
        fi, miss = fellow_index(e["patient_id"])
        views = [((e["z"] - mu) / sd, e["probs"])]
        if aug and "z_aug" in e:
            views.append(((e["z_aug"] - mu) / sd, e["probs_aug"]))
        return {"views": [(T(z), T(p)) for z, p in views], "fi": torch.as_tensor(fi, device=dev),
                "miss": T(miss.astype(np.float32)), "y": torch.as_tensor(e["y"], device=dev)}

    tr, va, te = split_tensors("train", aug=True), split_tensors("val"), split_tensors("test")
    n = len(tr["y"])
    counts = np.bincount(E["train"]["y"], minlength=5).astype(float)
    cw = counts ** a.class_power; cw = cw / (cw * counts).sum() * counts.sum()
    sw = T(cw[E["train"]["y"]])
    head = FellowHead(tr["views"][0][0].shape[1]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    ks = torch.arange(4, device=dev)[None]
    tgt = (tr["y"][:, None] > ks).float()                   # P(grade > k) targets

    def predict(d):
        head.eval()
        with torch.no_grad():
            z, p = d["views"][0]
            return class_probs(head(z, z[d["fi"]], p, p[d["fi"]], d["miss"])).cpu().numpy()

    best, best_ep, stale, hist = -1.0, -1, 0, []
    bs = 512
    for ep in range(a.epochs):
        head.train()
        perm = torch.randperm(n, device=dev)
        for s in range(0, n, bs):
            i = perm[s:s + bs]; f = tr["fi"][i]
            vs = tr["views"][np.random.randint(len(tr["views"]))]
            vf = tr["views"][np.random.randint(len(tr["views"]))]   # fellow may come from another view
            zs = vs[0][i] + a.noise * torch.randn_like(vs[0][i])
            zf = vf[0][f] + a.noise * torch.randn_like(vf[0][f])
            logit = head(zs, zf, vs[1][i], vf[1][f], tr["miss"][i])
            loss = (nn.functional.binary_cross_entropy_with_logits(logit, tgt[i], reduction="none").mean(1)
                    * sw[i]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        pv = predict(va); yv = E["val"]["y"]
        sc = balanced(yv, decode(pv))
        hist.append({"epoch": ep + 1, "train_loss": float(loss), "val_balanced": sc,
                     "val_qwk": cohen_kappa_score(yv, decode(pv), weights="quadratic")})
        if sc > best:
            best, best_ep, stale = sc, ep + 1, 0
            torch.save(head.state_dict(), a.out / "head.pt")
        else:
            stale += 1
            if stale >= a.patience:
                break
        print(f"  ep {ep + 1:3d}  loss {float(loss):.4f}  val balanced {sc:.4f}  QWK {hist[-1]['val_qwk']:.4f}")

    head.load_state_dict(torch.load(a.out / "head.pt", map_location=dev))
    for s, d in (("val", va), ("test", te)):
        pr = predict(d)
        np.savez_compressed(a.out / f"predictions_{s}_fellowhead.npz", y=E[s]["y"], pred=decode(pr),
                            probs=pr.astype(np.float32), patient_id=E[s]["patient_id"],
                            image_id=E[s]["image_id"])
    yt = E["test"]["y"]; pt = decode(predict(te))
    base = decode(E["test"]["probs"])
    summ = {"best_epoch": best_ep, "val_balanced": best,
            "test": {"fellow_head": {"qwk": cohen_kappa_score(yt, pt, weights="quadratic"),
                                     "macro_f1": f1_score(yt, pt, average="macro", labels=G),
                                     "balanced": balanced(yt, pt), "accuracy": float(np.mean(pt == yt))},
                     "single_eye_same_embeddings": {"qwk": cohen_kappa_score(yt, base, weights="quadratic"),
                                                    "macro_f1": f1_score(yt, base, average="macro", labels=G),
                                                    "balanced": balanced(yt, base),
                                                    "accuracy": float(np.mean(base == yt))}},
            "history": hist}
    (a.out / "fellow_head.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps({k: v for k, v in summ.items() if k != "history"}, indent=1, default=float))


if __name__ == "__main__":
    main()

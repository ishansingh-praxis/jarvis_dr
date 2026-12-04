#!/usr/bin/env python3
"""Step 03 - staged training of RETFound Plus-LAFT-XAI on the real EyePACS cache.

Objective
---------
    L = L_ordinal
      + 0.5 * L_hierarchical    any-DR / referable / STDR / PDR heads
      + 0.2 * L_boundary        |y - yhat|^gamma on the continuous severity
      + 0.2 * L_contrastive     ordinal-distance-weighted supervised contrastive
      + 0.3 * L_lesion          A3 expert supervision
      + 0.1 * L_PA              pathology/anatomy probe consistency
      + w(t) * L_XAI            attribution-lesion Dice, 0 -> 0.02 -> 0.05
      + 0.3 * L_CBF             class-balanced focal, a moderate auxiliary

Schedule
--------
    Stage 1  backbone frozen                       head 1e-4
    Stage 2  + GLA-LoRA adapters                   head 1e-4, lora 5e-5
    Stage 3  + last 33% of transformer blocks      head 5e-5, lora 5e-5, bb 5e-6
    Stage 4  near-full fine-tuning                 head 2e-5, lora 2e-5, bb 5e-6

After every epoch the per-sample losses are folded into the hard-example miner
and the sampler is rebuilt, so the next epoch draws harder on the Mild/Moderate/
Severe boundary cases the model is currently getting wrong.

Model selection is on 0.5*QWK + 0.3*MacroF1 + 0.2*minority-recall, never on
accuracy: a model that predicts "No DR" for everything scores 0.73 accuracy on
EyePACS and is clinically useless.

    python scripts/03_train.py --samples-per-epoch 4000 --batch-size 4
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import os
import sys
import time
from pathlib import Path

# NOTE: capping OMP_NUM_THREADS/MKL_NUM_THREADS/etc to 1 here was tried and
# measured this session - it made real training ~25-30% SLOWER (1.5-1.58
# img/s vs the ~2.0-2.1 img/s baseline at the same step range with 16
# DataLoader workers), not faster. Deliberately not applied. See
# outputs/session_report.pdf for the measurement.

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.data.r8_cache import open_cache  # noqa: E402
from dr.config import CACHE_DIR, OUT_DIR, RAW_DIR, StageCfg, default_config  # noqa: E402
from dr.csv_export import save_csv_alongside  # noqa: E402
from dr.data.eyepacs import CachedEyePACS, seed_worker  # noqa: E402
from dr.metrics import diagnostic_metrics, ordinal_metrics  # noqa: E402
from dr.model import build_model  # noqa: E402
from dr.screening import screening_selection_score  # noqa: E402
from dr.sampling import (HardExampleState, make_sampler,  # noqa: E402
                         mining_report, update_hardness)
from dr.modules.a3_lesion_moe import lesion_supervision_loss  # noqa: E402
from dr.modules.a5_fusion_gnn import pathology_anatomy_consistency  # noqa: E402
from dr.modules.a6_ordinal import (boundary_loss, coral_decode,  # noqa: E402
                                   class_balanced_focal_loss, dqk_loss,
                                   hierarchical_loss, ordinal_contrastive_loss,
                                   ordinal_loss, LossQueue)
from dr.modules.a9_xai import attribution_mass_loss  # noqa: E402
from dr.modules.a9_xai import (attribution_consistency_loss,  # noqa: E402
                               xai_weight_for_stage)
from dr.modules.a10_uncertainty import build_calibrator  # noqa: E402
from dr.modules.a11_domain_adapt import dafa_loss  # noqa: E402
from dr.modules.external_lesion_batches import build_idrid_ddr_sample  # noqa: E402

BATCH_KEYS = ("image", "crops", "anatomy", "quality_axes", "hardness",
              "lesfeat", "lesfeat_ok", "pair_key")          # last three: R9 (ignored unless cfg.r9)


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


def make_amp(cfg, device):
    """Wire up TrainCfg.amp, which was previously defined but never consulted
    anywhere in the training loop - dead config, same bug pattern as
    BackboneCfg.retfound_fallback was.

    bf16 needs no loss scaling and is safe on CPU and on CUDA Ampere+; fp16
    (older CUDA) needs a GradScaler. MPS autocast is documented in this repo
    as flaky for some ops, so it stays opt-in via the same flag rather than
    silently auto-enabling - this function will not turn amp on for MPS even
    if cfg.train.amp is True, since the config's own comment says why not.
    """
    enabled = bool(cfg.train.amp) and device.type in ("cuda", "cpu")
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif device.type == "cpu":
        dtype = torch.bfloat16
    else:
        dtype = torch.float16
    use_scaler = enabled and device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    if cfg.train.amp and device.type == "mps":
        print("[amp] cfg.train.amp is set but device is MPS - staying off "
              "(known-flaky autocast ops on this backend, see TrainCfg.amp)")
    elif enabled:
        print(f"[amp] enabled: autocast dtype={dtype}, "
              f"GradScaler={'on' if use_scaler else 'off (not needed for bf16)'}")
    return enabled, dtype, scaler


class EMA:
    """Exponential moving average of the trainable parameters only (not the
    frozen backbone - no memory cost there).

    Under grad_accum=8 (effective batch 16, per run_50pct.sh) and a frozen
    backbone, this run's entire trainable budget is 14-15M parameters seeing
    very few effective optimizer steps (a few thousand across an entire
    multi-stage run at this data scale) - each one noisier, proportionally,
    than in a full end-to-end fine-tune with a large batch. Polyak/EMA
    averaging is a standard, well-established fix for exactly this: it costs
    one shadow copy of the SMALL trainable parameter set and typically gives
    a measurably more stable evaluation/selection checkpoint. It was entirely
    absent from this training loop before now.
    """

    def __init__(self, params: list[torch.Tensor], decay: float = 0.995):
        self.decay = decay
        self.params = params
        self.shadow = [p.detach().clone() for p in params]

    @torch.no_grad()
    def update(self):
        for s, p in zip(self.shadow, self.params):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def swap_in(self) -> list[torch.Tensor]:
        """Copies EMA weights into `self.params` in place; returns the raw
        weights so they can be restored with `swap_out`."""
        backup = [p.detach().clone() for p in self.params]
        for s, p in zip(self.shadow, self.params):
            p.data.copy_(s)
        return backup

    @torch.no_grad()
    def swap_out(self, backup: list[torch.Tensor]):
        for b, p in zip(backup, self.params):
            p.data.copy_(b)


def _r9_cpu(o):
    if torch.is_tensor(o):
        return o.detach().to("cpu", copy=True)
    if isinstance(o, dict):
        return {k: _r9_cpu(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(_r9_cpu(v) for v in o)
    return o


def _r9_snapshot(model, opt, sched, scaler, ema, hard) -> dict:
    """R9 gate: full training state in host RAM, so a rejected epoch can be rolled back exactly."""
    import copy
    return {"model": _r9_cpu(model.state_dict()), "opt": _r9_cpu(opt.state_dict()),
            "sched": copy.deepcopy(sched.state_dict()), "scaler": copy.deepcopy(scaler.state_dict()),
            "ema": [s.detach().to("cpu", copy=True) for s in ema.shadow] if ema is not None else None,
            "hard": {k: np.array(getattr(hard, k), copy=True) for k in ("hardness", "seen", "boundary", "lowconf")}}


def _r9_restore(sn, model, opt, sched, scaler, ema, hard) -> None:
    model.load_state_dict(sn["model"])
    opt.load_state_dict(sn["opt"])
    sched.load_state_dict(sn["sched"])
    if sn["scaler"]:
        scaler.load_state_dict(sn["scaler"])
    if ema is not None and sn["ema"] is not None:
        for d, s in zip(ema.shadow, sn["ema"]):
            d.copy_(s.to(d.device))
    for k, v in sn["hard"].items():
        getattr(hard, k)[...] = v


def _r9_log_reject(out_dir, stage, stage_epoch, epoch, attempt, score, target, vm) -> None:
    p = Path(out_dir) / "rejected_epochs.csv"
    new = not p.exists()
    with open(p, "a") as f:
        if new:
            f.write("time_utc,stage,stage_epoch,epoch,attempt,score,r8_target,qwk,f1_macro,"
                    + ",".join(f"recall_g{g}" for g in range(5)) + "\n")
        f.write(",".join([time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()), stage, str(stage_epoch), str(epoch),
                          str(attempt), f"{score:.5f}", f"{target:.5f}",
                          f"{vm.get('quadratic_weighted_kappa', float('nan')):.5f}",
                          f"{vm.get('f1_macro', float('nan')):.5f}"]
                         + [f"{vm.get(f'recall_grade_{g}', float('nan')):.4f}" for g in range(5)]) + "\n")


def model_inputs(b: dict) -> dict:
    return {k: b[k] for k in BATCH_KEYS if k in b}


class AuxLesionSource:
    """Cycles through real IDRiD/DDR annotated images for auxiliary training.

    Kept separate from the EyePACS sampler entirely: these images have no DR
    grade, so they never enter `make_sampler`/`HardExampleState`, and their
    loss only touches the lesion evidence maps and the attribution map, not
    the ordinal/hierarchical/boundary/contrastive heads.
    """

    def __init__(self, root: Path, cfg, device, seed: int = 1337):
        from dr.data.lesion_datasets import discover_all
        records, found = discover_all(root)
        if not records:
            raise SystemExit(
                f"--aux-lesion-masks was set but no annotated records were "
                f"found under {root}. Run scripts/11_download_lesions.py "
                f"first, or drop --aux-lesion-masks.")
        self.records = records
        self.cfg = cfg
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(records))
        self.pos = 0
        print(f"[aux] {len(records)} real ophthalmologist-annotated images "
              f"from {list(found)} available for auxiliary co-training")

    def _next_record(self):
        if self.pos >= len(self.order):
            self.order = self.rng.permutation(len(self.records))
            self.pos = 0
        rec = self.records[self.order[self.pos]]
        self.pos += 1
        return rec

    def next_batch(self, batch_size: int, mask_size: int):
        """Concatenate `batch_size` single-image samples into one batch.

        Skips unreadable images / images with no annotated pixels (see
        `build_idrid_ddr_sample`) and keeps drawing until it has enough, up
        to a generous retry cap so a few corrupt files can't hang training.
        """
        batches, targets, valids = [], [], []
        tries = 0
        while len(batches) < batch_size and tries < batch_size * 8:
            tries += 1
            rec = self._next_record()
            sample = build_idrid_ddr_sample(rec, self.cfg, self.device, mask_size)
            if sample is None:
                continue
            b, t, v = sample
            batches.append(b); targets.append(t); valids.append(v)
        if not batches:
            return None
        keys = batches[0].keys()
        merged = {k: torch.cat([b[k] for b in batches], dim=0) for k in keys}
        target_masks = torch.cat(targets, dim=0)              # (B,n,S,S)
        valid = torch.stack(valids, dim=0)                    # (B,n)
        return merged, target_masks, valid


def selection_score(m: dict, weights: dict, minority: tuple) -> float:
    """0.5*QWK + 0.3*MacroF1 + 0.2*minority recall - the early-stopping target."""
    rec = np.nanmean([m.get(f"recall_grade_{g}", np.nan) for g in minority])
    parts = {"qwk": m.get("quadratic_weighted_kappa", 0.0),
             "macro_f1": m.get("f1_macro", 0.0),
             "minority_recall": 0.0 if not np.isfinite(rec) else rec}
    return float(sum(weights.get(k, 0.0) * v for k, v in parts.items()))


@torch.no_grad()
def evaluate_split(model, loader, device, n_grades: int = 5,
                   decode: str = "coral", amp_enabled: bool = False, amp_dtype=None):
    # Validation uses the same autocast precision as training (bf16 on Ampere+). Without it the
    # forward runs in strict FP32, which on an A100 made one validation pass several times slower
    # than the training epoch it follows. Outputs are cast back to float32 before any metric.
    model.eval()
    P, Y, L, C = [], [], [], []
    for batch in loader:
        b = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.bfloat16,
                            enabled=bool(amp_enabled)):
            out = model(model_inputs(b))
        P.append(out["ordinal"].class_probs.float().cpu().numpy())
        L.append(out["ordinal"].logits_ce.float().cpu().numpy())
        C.append(coral_decode(out["ordinal"].cum_probs.float()).cpu().numpy())
        Y.append(b["grade"].cpu().numpy())
    probs = np.concatenate(P); y = np.concatenate(Y); logits = np.concatenate(L)
    # argmax over the differenced categorical cannot reach the interior grades
    # when the threshold gaps are narrow; rank decoding can.  See coral_decode.
    pred = np.concatenate(C) if decode == "coral" else probs.argmax(1)
    m = {**diagnostic_metrics(y, pred, probs), **ordinal_metrics(y, pred)}
    for g in range(n_grades):                 # per-grade recall drives selection
        mask = y == g
        m[f"recall_grade_{g}"] = float((pred[mask] == g).mean()) if mask.any() else float("nan")
    return m, probs, y, logits


def apply_drop_path_to_trained_blocks(model) -> tuple[int, int]:
    """Stochastic depth only on ViT blocks whose own weights are training.

    The training loop puts the whole model in train mode, so with --drop-path > 0 a FROZEN
    block would still drop its residual branches at random: the head would learn on degraded
    features in stages 1-2 and be validated on clean ones. Blocks whose base weights are frozen
    (LoRA adapters alone don't count) get drop_prob 0; trained blocks keep their scheduled
    rate. Returns (blocks with drop-path active, blocks with a non-zero scheduled rate).
    """
    blocks = model.backbone.vit.blocks
    active = scheduled = 0
    for b in blocks:
        trains = any(p.requires_grad for n, p in b.named_parameters()
                     if not (n.endswith(".A") or n.endswith(".B")))
        has = False
        for name in ("drop_path1", "drop_path2", "drop_path"):
            m = getattr(b, name, None)
            if m is None or not hasattr(m, "drop_prob"):
                continue
            if not hasattr(m, "_dp_scheduled"):
                m._dp_scheduled = float(m.drop_prob)
            if m._dp_scheduled > 0:
                has = True
            m.drop_prob = m._dp_scheduled if trains else 0.0
        scheduled += has
        active += has and trains
    return active, scheduled


def undergrade_loss(ordi, y: torch.Tensor) -> torch.Tensor:
    """Asymmetric penalty for grading BELOW the true grade (correction stage only).

    relu(y - E[grade])^2 punishes the expected grade falling short of the label (over-grading is
    not penalised here), and 1[y>k] * softplus(-cum_logit_k) adds the positive-threshold half of
    the CORAL BCE again, i.e. an extra cost on every threshold the image should have crossed but
    did not. Targets: grade 2 called 0, grade 3-4 called < 3, the external cohort graded too low.
    """
    yf = y.to(ordi.expected_grade.dtype)
    short = F.relu(yf - ordi.expected_grade).pow(2).mean()
    t = (y.unsqueeze(1) > torch.arange(ordi.cum_logits.shape[1],
                                       device=y.device).unsqueeze(0)).to(ordi.cum_logits.dtype)
    missed = (t * F.softplus(-ordi.cum_logits)).mean()
    return short + missed


def compute_losses(out: dict, b: dict, cfg, counts_t, w_xai: float, model=None,
                   w_under: float = 0.0, w_kd: float = 0.0):
    """The full objective; returns (total, per-term dict, per-sample loss).

    When cfg.loss.learned_weights is set, the seven hand-tuned LossCfg
    weights (w_ordinal..w_cbf) are replaced by `model.loss_weighting`
    (HomoscedasticLossWeighting): a learned log-variance per term instead of
    a fixed constant. lambda_XAI stays on its own stage schedule regardless -
    that gating is deliberate (see xai_weight_for_stage) and should not be
    re-learned away.
    """
    y = b["grade"]
    ordi = out["ordinal"]
    lo = cfg.loss

    r8 = getattr(cfg, "r8", None) or {}
    eps = float(r8.get("label_smoothing", 0.0))
    if eps > 0:
        # soft grade distribution: (1-eps) on the label, eps split over the ADJACENT grades only
        K = ordi.class_probs.shape[1]
        oh = F.one_hot(y, K).float()
        nb = torch.zeros_like(oh)
        nb[:, 1:] += oh[:, :-1]; nb[:, :-1] += oh[:, 1:]
        soft = (1 - eps) * oh + eps * nb / nb.sum(1, keepdim=True).clamp_min(1)
        t_soft = 1 - soft.cumsum(1)[:, :-1]                 # P(Y > k), k = 0..K-2
        l_ord = F.binary_cross_entropy_with_logits(ordi.cum_logits, t_soft.to(ordi.cum_logits.dtype))
    else:
        l_ord = ordinal_loss(ordi, y)
    # detached sample memory for the batch-statistic terms (contrastive / DQK / hierarchical
    # weights); None = per-batch statistics only
    q = getattr(model, "loss_queue", None) if model is not None else None
    q = q if (q is not None and q.size > 0 and model.training) else None
    pos_rate = None
    if q is not None:
        _ks = torch.as_tensor(cfg.head.hierarchy_thresholds, device=y.device).unsqueeze(0)
        pos_rate = q.pos_rate((y.unsqueeze(1) >= _ks).float())
    l_hier = hierarchical_loss(ordi, y, cfg.head.hierarchy_thresholds, pos_rate=pos_rate)
    l_bnd = boundary_loss(ordi, y, lo.boundary_gamma)
    l_con = ordinal_contrastive_loss(ordi.projection, y, lo.contrastive_temp, memory=q)
    _nch = int(r8.get("lesion_channels", 6))
    _valid = None
    if _nch < b["lesion_masks"].shape[1]:
        _valid = torch.zeros(b["lesion_masks"].shape[:2], device=y.device)
        _valid[:, :_nch] = 1.0
    l_les = lesion_supervision_loss(
        out["moe"], b["lesion_masks"],
        (b["lesion_masks"].amax((2, 3)) > 0.5).float(), valid=_valid)
    l_pa = pathology_anatomy_consistency(out["fusion"])
    l_cbf = class_balanced_focal_loss(ordi.logits_ce, y, counts_t, lo.cb_beta,
                                      lo.focal_gamma,
                                      weight_power=cfg.sampling.class_weight_power)
    if w_xai > 0:
        if getattr(cfg.xai, "loss", "dice") == "mass":
            _grid = getattr(getattr(model, "fusion", None), "pool_grid", 7) if model is not None else 7
            l_xai = attribution_mass_loss(out["attribution"], b["lesion_masks"], grid=_grid)
        else:
            l_xai = attribution_consistency_loss(out["attribution"], b["lesion_masks"])
    else:
        # keep the term in the log but out of the graph while lambda is zero
        l_xai = out["attribution"].sum().detach() * 0.0

    terms = {"ord": l_ord, "hier": l_hier, "bnd": l_bnd, "con": l_con,
             "les": l_les, "pa": l_pa, "cbf": l_cbf}

    # --- DR-NOVA: DQK-Loss, attacking the QWK-is-too-low weakness directly --
    l_dqk = None
    if getattr(lo, "use_dqk_loss", False):
        l_dqk = dqk_loss(ordi.class_probs, y, ordi.class_probs.shape[1], memory=q)
        terms["dqk"] = l_dqk

    if model is not None and getattr(model, "loss_weighting", None) is not None:
        weighted_total, _ = model.loss_weighting(terms)
        total = weighted_total + w_xai * l_xai
    else:
        total = (lo.w_ordinal * l_ord + lo.w_hierarchical * l_hier
                 + lo.w_boundary * l_bnd + lo.w_contrastive * l_con
                 + lo.w_lesion * l_les + lo.w_pa * l_pa
                 + lo.w_cbf * l_cbf + w_xai * l_xai)
        if l_dqk is not None:
            total = total + lo.w_dqk * l_dqk

    if w_kd > 0 and "kd_probs" in b:
        # R9: born-again self-distillation from the R8 seed-101 teacher (train split only)
        from dr.r9_extras import kd_loss
        l_kd = kd_loss(ordi.class_probs, b["kd_probs"], b["kd_ok"])
        terms["kd"] = l_kd
        total = total + w_kd * l_kd

    if w_under > 0:
        # correction stage only (StageCfg.corrections); outside it w_under is 0 and this is skipped
        l_under = undergrade_loss(ordi, y)
        terms["under"] = l_under
        total = total + w_under * l_under

    # --- DR-NOVA: DAFA domain-adversarial term, attacking the domain-shift --
    # weakness. A genuine no-op whenever the batch carries no domain label -
    # exactly the case for ordinary single-corpus EyePACS training - so this
    # adds zero cost/effect until a labelled external-domain batch is mixed in.
    domain_logits = out.get("domain_logits")
    if domain_logits is not None and "domain_id" in b:
        l_dafa = dafa_loss(domain_logits, b["domain_id"])
        terms["dafa"] = l_dafa
        total = total + cfg.domain_adapt.loss_weight * l_dafa

    # per-sample loss for the hard-example miner: the sample-separable terms only
    with torch.no_grad():
        t = (y.unsqueeze(1) > torch.arange(ordi.cum_logits.shape[1],
                                           device=y.device).unsqueeze(0)).float()
        ps = F.binary_cross_entropy_with_logits(ordi.cum_logits, t,
                                                reduction="none").mean(1)
        ps = ps + lo.w_boundary * (ordi.expected_grade - y).abs() ** lo.boundary_gamma

    terms["xai"] = l_xai
    if q is not None:
        q.push(ordi.projection, ordi.class_probs, y)      # after the loss: a batch never sees itself
    return total, terms, ps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--backbone", type=str, default=None)
    ap.add_argument("--retfound-ckpt", type=str, default=None,
                    help="path or 'repo:file' of real RETFound weights; "
                         "'none' clears it for a non-RETFound ablation")
    ap.add_argument("--allow-no-retfound", action="store_true",
                    help="ablation escape hatch; training normally hard-fails "
                         "when the RETFound checkpoint cannot be loaded")
    ap.add_argument("--pretrained", action="store_true",
                    help="initialise the backbone from timm ImageNet weights. "
                         "Only meaningful with --retfound-ckpt none, and the "
                         "only sane init for the ViT-Small baseline arm")
    ap.add_argument("--no-alpp", action="store_true",
                    help="disable the learned A2 preprocessing. ALPP sits in "
                         "front of the backbone, so even with every ViT block "
                         "frozen each step still backprops through all "
                         "1+n_crops passes to reach it - measured at ~30x the "
                         "step time. Off is what the pre-ALPP baseline arm ran")
    ap.add_argument("--lesion-encoder", type=Path, default=None,
                    help="checkpoint from scripts/10_lesion_pretrain.py")
    ap.add_argument("--stage-epochs", type=str, default=None,
                    help="comma-separated override, e.g. 2,3,3,3")
    ap.add_argument("--patience", type=int, default=None,
                    help="epochs without selection-score gain before early stopping")
    ap.add_argument("--global-size", type=int, default=None)
    ap.add_argument("--crop-input", type=int, default=None)
    ap.add_argument("--crop-size", type=int, default=None,
                    help="local window size in CACHE pixels (default: config, 320 for a 1024 px cache). Must match the field fraction the cache was built for: 320/1024 = 160/512.")
    ap.add_argument("--n-crops", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--calib-batch", type=int, default=4,
                    help="batch for the GLA-LoRA calibration pass. Its gradient "
                         "term needs grads for the whole backbone at once, so on "
                         "a ViT-Large this is the peak-memory moment of the run")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--samples-per-epoch", type=int, default=None)
    ap.add_argument("--max-val", type=int, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--tag", type=str, default="retfound_plus_laft_xai")
    ap.add_argument("--noise-weights", type=Path, default=None,
                    help="CSV with columns image_id,weight from "
                         "scripts/27_flag_label_noise.py. Multiplies each training "
                         "image's sampling probability (weight<1 down-weights "
                         "probable label errors).")
    ap.add_argument("--crt-epochs", type=int, default=None,
                    help="epochs of the decoupled-head stage s5_crt (default 3; 0 removes it)")
    ap.add_argument("--seed", type=int, default=None,
                    help="training seed (default: config, 1337). Run >=3 seeds with "
                         "distinct --tag values and report mean +/- SD.")
    ap.add_argument("--select", choices=("ordinal", "screening"), default=None,
                    help="model-selection objective. 'ordinal' = 0.5*QWK + "
                         "0.3*MacroF1 + 0.2*minority recall; 'screening' = the "
                         "fraction of patients cleared at the NPV constraint")
    ap.add_argument("--select-weights", type=str, default=None,
                    help="override the 'ordinal' selection weights, e.g. "
                         "'qwk=1' or 'qwk=0.7,macro_f1=0.3' (keys: qwk, macro_f1, minority_recall)")
    ap.add_argument("--sampling-power", type=float, default=None,
                    help="sampler class weight n^power (default -0.5; 0 = natural class mix)")
    ap.add_argument("--class-weight-power", type=float, default=None,
                    help="loss class weight n^power in the CB-focal term (default -0.25; 0 = unweighted)")
    ap.add_argument("--npv-target", type=float, default=None,
                    help="NPV the cleared bucket must hold under --select screening")
    ap.add_argument("--no-unfreeze", action="store_true",
                    help="force every stage to head+LoRA only. Backbone "
                         "unfreezing needs ~3.1 GB of accelerator memory for a "
                         "ViT-Large; use this when the run is memory-capped.")
    ap.add_argument("--calib-device", default=None,
                    help="device for the one-off GLA-LoRA importance probe. The "
                         "probe unfreezes the whole backbone and retains every "
                         "block output, so on a ViT-Large it peaks ~3.1 GB - "
                         "well above a memory-capped run's training footprint. "
                         "Pass 'cpu' to keep that spike off the accelerator; the "
                         "allocated ranks are identical either way.")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="recompute transformer block activations in the "
                         "backward pass instead of storing them. Costs ~30%% "
                         "throughput and buys back most of the activation "
                         "memory - the difference between fitting a ViT-Large "
                         "with six local crops under a hard memory cap and not.")
    ap.add_argument("--decode", choices=("coral", "argmax"), default="coral",
                    help="how to turn the ordinal head into a grade. 'coral' "
                         "counts exceeded thresholds (canonical); 'argmax' takes "
                         "the differenced categorical and cannot reach interior "
                         "grades when the threshold gaps are narrow.")
    ap.add_argument("--no-init-ladder-from-prior", action="store_true",
                    help="keep the CORAL ladder at its uniform data-independent "
                         "initialisation instead of seeding b_k = logit(P(Y>k)) "
                         "on the training class counts (Objective 1 fix, on by "
                         "default).")
    ap.add_argument("--learned-loss-weights", action="store_true",
                    help="opt in to learned (Kendall) loss weighting. Off by default: in the "
                         "32-epoch run every term's weight drifted at the same optimiser-driven "
                         "rate regardless of its loss scale, so it did not balance anything")
    ap.add_argument("--loss-queue", type=int, default=None,
                    help="size of the detached sample memory behind the contrastive, DQK and "
                         "hierarchical-weight terms (0 = per-batch only). These terms are "
                         "statistics over a batch and are degenerate at micro-batch 2-8")
    ap.add_argument("--amp", action="store_true",
                    help="enable mixed precision (bf16 on CPU/CUDA-Ampere+, "
                         "fp16+GradScaler on older CUDA). No effect on MPS - "
                         "known-flaky autocast ops there, stays off regardless.")
    ap.add_argument("--drop-path", type=float, default=None,
                    help="stochastic-depth rate on the ViT blocks (default: config, 0 = off)")
    ap.add_argument("--layer-decay", type=float, default=None,
                    help="layer-wise LR decay for the backbone (0/1 = off). Block i trains at "
                         "backbone_lr * decay^(depth-i). Use together with --backbone-lr: the "
                         "default 5e-6 is for a single flat LR and is too small as the top-block LR")
    ap.add_argument("--stage-override", action="append", default=[],
                    help="R8: per-stage settings, e.g. 's4_full:backbone_lr=1e-4,layer_decay=0.75' (repeatable)")
    ap.add_argument("--backbone-lr", type=float, default=None,
                    help="override backbone_lr in every stage that trains the backbone")
    ap.add_argument("--ema-decay", type=float, default=None,
                    help="Polyak/EMA decay for the trainable parameters, "
                         "evaluated alongside the raw weights each epoch and "
                         "used for checkpoint selection when it scores better. "
                         "0 disables. Default (config) is 0.995, tuned for the "
                         "few-thousand-step regime a small dataset + grad_accum "
                         "produces - not the 0.999+ used in large-batch training.")
    ap.add_argument("--ladder-lr-mult", type=float, default=None,
                    help="train ordinal.b0/deltas at head_lr * this multiplier "
                         "instead of at head_lr directly. Default (config) is "
                         "10x; the evidence pack found the ladder moves by "
                         "~1e-4 over a full run at 1x, which is why Mild/"
                         "Severe recall is pinned at zero regardless of "
                         "sampling or loss re-weighting.")
    ap.add_argument("--xai-loss", choices=("dice", "mass"), default=None,
                    help="attribution-consistency loss: 'dice' (original, floors near 0.99 at a "
                         "7x7 attribution grid) or 'mass' (-log attribution mass on lesion cells "
                         "at the attribution grid; see a9_xai.attribution_mass_loss)")
    ap.add_argument("--s5-correct", type=int, default=None, metavar="EPOCHS",
                    help="replace the s5_crt stage with the correction stage 's5_correct' of EPOCHS "
                         "epochs: starts from best.pt, last half of the backbone + LoRA + heads "
                         "trainable at low LR, sampling power -0.5, and (CorrectionCfg) colour/"
                         "white-balance + JPEG/noise/blur augmentation, the under-grading penalty "
                         "and a uniform average of the stage's epoch weights (scored on validation; "
                         "kept as best.pt only if it beats every epoch)")
    ap.add_argument("--undergrade-weight", type=float, default=None,
                    help="weight of the under-grading penalty in the correction stage (default 0.5)")
    ap.add_argument("--xai-weight", type=str, default=None,
                    help="override the lambda_XAI stage schedule, e.g. '0.02' for a "
                         "constant weight in every stage or '0,0.02,0.05,0.05' for a "
                         "per-stage schedule. The default schedule holds lambda_XAI at "
                         "zero through stages 1-2 so attribution is not tied to lesion "
                         "masks while attention is still noise; a run that never reaches "
                         "stage 3 therefore never applies the attribution-consistency "
                         "loss at all, which is what this flag exists to fix.")
    ap.add_argument("--threads", type=int, default=None,
                    help="cap intra-op CPU threads (e.g. half the core count)")
    ap.add_argument("--time-budget-min", type=float, default=None,
                    help="stop cleanly once this much wall time has elapsed")
    ap.add_argument("--aux-lesion-masks", action="store_true",
                    help="Objective 4 follow-up: periodically fold a small "
                         "batch of real IDRiD/DDR ophthalmologist-annotated "
                         "images into training as an auxiliary lesion "
                         "(Dice+BCE) + attribution-consistency loss, using "
                         "`lesion_supervision_loss`'s `valid` mask so only "
                         "the four channels IDRiD/DDR actually annotate "
                         "(MA/HE/EX_H/EX_S) are scored. These images carry no "
                         "DR grade and never touch the ordinal/hierarchical/ "
                         "contrastive losses or the sampler - they only "
                         "sharpen the lesion evidence and attribution maps "
                         "the grading head and A9 explanations depend on.")
    ap.add_argument("--aux-lesion-root", type=Path, default=RAW_DIR / "lesion",
                    help="root of the downloaded IDRiD/DDR annotations")
    ap.add_argument("--aux-lesion-every", type=int, default=5,
                    help="fold in one auxiliary real-mask batch every N "
                         "training steps")
    ap.add_argument("--aux-lesion-batch", type=int, default=2,
                    help="images per auxiliary batch")
    ap.add_argument("--aux-lesion-weight", type=float, default=0.3,
                    help="weight applied to the auxiliary lesion+xai loss "
                         "before it is added to the main step's gradient")
    # ---- R8 (docs/R8_methodology_plan.md); every option off by default ----
    ap.add_argument("--r8-preproc", choices=["raw", "rmln_g", "rmln_lc", "graham", "masked_local_norm", "graham_original", "colornorm_graham", "colornorm"], default=None,
                    help="R8: one preprocessing for every image (R8 JPEG cache only)")
    ap.add_argument("--colour-ref", type=Path, default=None, help="R8: LAB reference JSON for colour normalisation")
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="R8: ordinal label smoothing to ADJACENT grades (eps), applied to the CORAL targets")
    ap.add_argument("--under-main", type=float, default=0.0,
                    help="R8: under-grading penalty weight in the stages listed by --under-stages")
    ap.add_argument("--under-stages", default="3,4", help="R8: 1-based stage numbers for --under-main")
    ap.add_argument("--robust-from-stage", type=int, default=0,
                    help="R8: robustness augmentation (colour/gamma/JPEG/noise/blur) from this 1-based stage "
                         "through stage 4 (0 = only in a corrections stage, the old behaviour)")
    ap.add_argument("--lesion-channels", type=int, default=6,
                    help="R8: supervise only the first N lesion channels (4 = MA HE EX_H EX_S; NV/ME unsupervised)")
    ap.add_argument("--loss-w", default="", help="R8: override fixed loss weights, e.g. contrastive=0.1,pa=0")
    ap.add_argument("--dry-run", action="store_true",
                    help="parse the command, build the datasets, load one train/val sample, then exit (pipeline test)")
    ap.add_argument("--lesion-thresholds", default=None,
                    help="R8: binarise lesion maps per channel, e.g. 0.15,0.8,0.8,0.45 (segmenter_test.json)")
    ap.add_argument("--ablate", default="", help="R8 P13: comma list of model components to switch off (cfg.ablate)")
    ap.add_argument("--no-augment", action="store_true", help="diagnostics only: train without any augmentation")
    ap.add_argument("--select-smooth", type=int, default=1,
                    help="R8: select on the mean score of the last N epochs of the current stage and save the "
                         "AVERAGE of those N epochs' weights as best.pt (1 = single-epoch selection)")
    # ---- R9 (src/dr/r9_extras.py); every option off by default ----
    ap.add_argument("--r9", action="store_true", help="R9: enable the R9 head (lesion-feature shortcut + fellow eye)")
    ap.add_argument("--r9-lesfeat-dir", type=Path, default=None, help="R9: folder with features_*.npz")
    ap.add_argument("--r9-no-fellow", action="store_true", help="R9: lesion shortcut only, no fellow-eye fusion")
    ap.add_argument("--r9-feat-drop", type=float, default=0.3)
    ap.add_argument("--r9-fellow-drop", type=float, default=0.3)
    ap.add_argument("--r9-teacher", type=Path, default=None, help="R9: teacher_train.npz (image_id, probs)")
    ap.add_argument("--r9-kd-weight", default="0.3,0.3,0.3,0.3,0", help="R9: distillation weight per stage")
    ap.add_argument("--r9-gate-ref", type=Path, default=None,
                    help="R9: R8 history.csv; every epoch must beat R8's score at the same (stage, stage epoch)")
    ap.add_argument("--r9-max-retries", type=int, default=3, help="R9: re-runs of one epoch that fails the gate")
    ap.add_argument("--r9-max-retries-run", type=int, default=12, help="R9: total gate re-runs in the whole run")
    ap.add_argument("--r9-s4-global", type=int, default=0, help="R9: global view size in stage 4+ (e.g. 640)")
    ap.add_argument("--r9-s4-from-best", action="store_true", help="R9: start stage 4 from best.pt (S3 window average)")
    ap.add_argument("--r9-swa-stage", default="", help="R9: also keep a running weight average in this stage")
    ap.add_argument("--r9-s5-guard", type=float, default=0.0, help="R9: an S5 epoch needs G0 recall >= this to be selected")
    args = ap.parse_args()

    cfg = default_config()
    if args.r8_preproc: cfg.preproc.r8_preproc = args.r8_preproc
    if args.ablate: cfg.ablate = tuple(x.strip() for x in args.ablate.split(",") if x.strip())
    if args.lesion_thresholds:
        cfg.preproc.lesion_thresholds = tuple(float(x) for x in args.lesion_thresholds.split(","))
    if args.colour_ref: cfg.preproc.colour_ref = str(args.colour_ref)
    if args.loss_w:
        for kv in args.loss_w.split(","):
            k, v = kv.split("=")
            if not hasattr(cfg.loss, f"w_{k.strip()}"):
                ap.error(f"--loss-w: no loss weight w_{k.strip()}")
            setattr(cfg.loss, f"w_{k.strip()}", float(v))
    cfg.r8 = {"label_smoothing": args.label_smoothing, "under_main": args.under_main,
              "under_stages": [int(x) for x in args.under_stages.split(",") if x.strip()],
              "robust_from_stage": args.robust_from_stage, "lesion_channels": args.lesion_channels,
              "select_smooth": max(1, args.select_smooth)}
    if args.batch_size: cfg.train.batch_size = args.batch_size
    if args.backbone: cfg.backbone.name = args.backbone
    if args.retfound_ckpt:
        cfg.backbone.retfound_ckpt = (
            None if args.retfound_ckpt.lower() == "none" else args.retfound_ckpt)
        if args.retfound_ckpt.lower() == "none":
            # "none" must mean none: with the HuggingFace fallback left in place the weights are still resolved
            # (from the local HF cache or the network) and loaded, silently defeating a no-RETFound run/ablation
            cfg.backbone.retfound_fallback = None
    if args.allow_no_retfound: cfg.backbone.require_retfound = False
    if args.pretrained: cfg.backbone.pretrained = True
    if args.no_alpp: cfg.preproc.alpp_enabled = False
    if args.global_size: cfg.preproc.global_size = args.global_size
    if args.crop_input: cfg.preproc.crop_input = args.crop_input
    if args.crop_size: cfg.preproc.crop_size = args.crop_size
    if args.n_crops is not None: cfg.preproc.n_crops = args.n_crops
    if args.workers is not None: cfg.train.num_workers = args.workers
    if args.grad_accum: cfg.train.grad_accum = args.grad_accum
    if args.seed is not None: cfg.train.seed = args.seed
    if args.stage_epochs:
        eps = [int(x) for x in args.stage_epochs.split(",")]
        cfg.train.stages = tuple(
            dataclasses.replace(s, epochs=e) for s, e in zip(cfg.train.stages, eps))
    if args.crt_epochs is not None:
        cfg.train.stages = tuple(
            s for s in (StageCfg(**{**s.__dict__, "epochs": args.crt_epochs})
                        if s.name == "s5_crt" else s for s in cfg.train.stages)
            if s.epochs > 0)
    if args.patience is not None:
        if args.patience < 1:
            ap.error("--patience must be at least 1")
        cfg.train.patience = args.patience
    if args.select: cfg.train.select_objective = args.select
    if args.select_weights:
        cfg.train.select_weights = {k.strip(): float(v) for k, v in
                                    (kv.split("=") for kv in args.select_weights.split(","))}
    if args.sampling_power is not None: cfg.sampling.power = args.sampling_power
    if args.class_weight_power is not None: cfg.sampling.class_weight_power = args.class_weight_power
    if args.no_init_ladder_from_prior: cfg.train.init_ladder_from_prior = False
    if args.learned_loss_weights: cfg.loss.learned_weights = True
    if args.loss_queue is not None: cfg.loss.queue_size = max(0, int(args.loss_queue))
    if args.amp: cfg.train.amp = True
    if args.ema_decay is not None: cfg.train.ema_decay = args.ema_decay
    if args.xai_loss: cfg.xai.loss = args.xai_loss
    if args.drop_path is not None: cfg.backbone.drop_path = args.drop_path
    if args.layer_decay is not None: cfg.train.layer_decay = args.layer_decay
    if args.backbone_lr is not None:
        cfg.train.stages = tuple(
            dataclasses.replace(s, backbone_lr=args.backbone_lr) if s.backbone_lr > 0 else s
            for s in cfg.train.stages)
    if args.ladder_lr_mult is not None: cfg.train.ladder_lr_mult = args.ladder_lr_mult
    if args.xai_weight:
        vals = tuple(float(x) for x in args.xai_weight.split(","))
        n = len(cfg.train.stages)
        cfg.xai.weight_schedule = vals if len(vals) > 1 else vals * n
        print(f"[setup] lambda_XAI schedule overridden -> {cfg.xai.weight_schedule}")
    if args.undergrade_weight is not None: cfg.correct.w_undergrade = args.undergrade_weight
    if args.s5_correct is not None:
        # after --backbone-lr on purpose: that flag rewrites every stage's backbone LR, and the
        # correction stage must keep its own (lower) one
        if args.s5_correct < 1:
            ap.error("--s5-correct needs at least 1 epoch")
        if not any(s.name == "s5_crt" for s in cfg.train.stages):
            ap.error("--s5-correct replaces the s5_crt stage, which this stage plan does not have")
        cfg.train.stages = tuple(
            StageCfg("s5_correct", args.s5_correct, train_backbone=True, train_lora=True,
                     unfreeze_frac=0.5, head_lr=2e-5, lora_lr=1e-5, backbone_lr=5e-6,
                     train_alpp=True, sampling_power=-0.5, corrections=True)
            if s.name == "s5_crt" else s for s in cfg.train.stages)
        print(f"[setup] stage 5 -> s5_correct, {args.s5_correct} epochs "
              f"(under-grading weight {cfg.correct.w_undergrade}, weight averaging from stage "
              f"epoch {cfg.correct.swa_start})")
    for so in args.stage_override:
        # after --backbone-lr / --s5-correct on purpose, so the override is the final word for that stage
        name, _, kvs = so.partition(":")
        if not any(s.name == name for s in cfg.train.stages):
            ap.error(f"--stage-override: no stage named {name!r} in this stage plan")
        upd = {}
        for kv in kvs.split(","):
            k, v = (x.strip() for x in kv.split("="))
            if k not in ("backbone_lr", "lora_lr", "head_lr", "layer_decay", "unfreeze_frac", "sampling_power"):
                ap.error(f"--stage-override: field {k!r} not supported")
            upd[k] = float(v)
        cfg.train.stages = tuple(dataclasses.replace(s, **upd) if s.name == name else s for s in cfg.train.stages)
        print(f"[setup] stage {name} overridden: {upd}")
    if args.npv_target: cfg.screening.npv_target = args.npv_target
    if args.no_unfreeze:
        cfg.train.stages = tuple(
            StageCfg(s.name, s.epochs, False, s.train_lora, 0.0,
                     s.head_lr, s.lora_lr, 0.0, s.train_alpp)
            for s in cfg.train.stages)
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg.device = args.device
    device = cfg.torch_device()
    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)

    cfg.r9 = ({"enabled": True, "lesfeat": args.r9_lesfeat_dir is not None, "fellow": not args.r9_no_fellow,
               "feat_drop": args.r9_feat_drop, "fellow_drop": args.r9_fellow_drop,
               "kd_weight": [float(x) for x in args.r9_kd_weight.split(",")],
               "teacher": str(args.r9_teacher) if args.r9_teacher else None,
               "lesfeat_dir": str(args.r9_lesfeat_dir) if args.r9_lesfeat_dir else None,
               "gate_ref": str(args.r9_gate_ref) if args.r9_gate_ref else None,
               "s4_global": args.r9_s4_global, "s4_from_best": args.r9_s4_from_best,
               "swa_stage": args.r9_swa_stage, "s5_guard": args.r9_s5_guard}
              if args.r9 else None)
    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.json")
    if cfg.r9:
        (out_dir / "r9_settings.json").write_text(json.dumps(cfg.r9, indent=2))
    (out_dir / "r8_settings.json").write_text(json.dumps({**cfg.r8, "r8_preproc": cfg.preproc.r8_preproc,
        "colour_ref": cfg.preproc.colour_ref, "loss_weights": {k: v for k, v in vars(cfg.loss).items() if k.startswith("w_")},
        "argv": sys.argv}, indent=2))

    print(f"[setup] device = {device}  threads = {torch.get_num_threads()}")
    if cfg.train.select_objective == "screening":
        print(f"[setup] selecting on SCREENING: maximise the fraction cleared "
              f"subject to NPV >= {cfg.screening.npv_target} for grade >= "
              f"{cfg.screening.task_grade} (sight-threatening DR)")
    if args.no_unfreeze:
        print("[setup] --no-unfreeze: every stage runs head+LoRA only")
    train_ds = open_cache(args.cache, "train", augment=not args.no_augment, cfg=cfg)
    val_ds = open_cache(args.cache, "val", augment=False, cfg=cfg)
    rng = np.random.default_rng(cfg.train.seed)
    if args.max_train and args.max_train < len(train_ds):
        train_ds.idx = rng.choice(train_ds.idx, args.max_train, replace=False)
    if args.max_val and args.max_val < len(val_ds):
        # monitoring subset only; the reported test metrics use the full split
        val_ds.idx = rng.choice(val_ds.idx, args.max_val, replace=False)
    print(f"[data] train={len(train_ds)}  val={len(val_ds)}")
    if cfg.r9:
        from dr.r9_extras import attach_r9, load_lesion_features, load_teacher
        _feats = load_lesion_features(args.r9_lesfeat_dir)[0] if args.r9_lesfeat_dir else None
        _teach = load_teacher(args.r9_teacher) if args.r9_teacher else None
        print(f"[r9] train {attach_r9(train_ds, _feats, _teach)} | val {attach_r9(val_ds, _feats, None)} "
              f"| settings {cfg.r9}", flush=True)
    if args.dry_run:
        _t, _v = train_ds[0], val_ds[0]
        for _p in ([args.noise_weights] if args.noise_weights else []) + ([cfg.preproc.colour_ref] if cfg.preproc.colour_ref else []):
            assert Path(_p).exists(), f"missing input file {_p}"
        print(f"[dry-run] OK preproc={cfg.preproc.r8_preproc} image {_t['image'].shape} crops {_t['crops'].shape} "
              f"lesions {_t['lesion_masks'].shape} val image {_v['image'].shape} | stages "
              f"{[(s.name, s.epochs) for s in cfg.train.stages]} | r8 {cfg.r8}")
        sys.exit(0)
    # the config default (1024) is only a default: record the cache that is actually being read, so the
    # saved config, the crop field fraction and every later script (05, 09, 21) agree with it
    _S = int(train_ds.images.shape[1])
    if cfg.preproc.cache_size != _S:
        print(f"[data] cache is {_S}px (config said {cfg.preproc.cache_size}px) - using {_S}")
        cfg.preproc.cache_size = _S
        cfg.save(out_dir / "config.json")
    if cfg.preproc.crop_size > _S:
        print(f"[data] WARNING: crop window {cfg.preproc.crop_size}px is larger than the {_S}px cache; pass --crop-size {round(0.3125 * _S)} (the 31% field fraction the lesion encoder was pretrained at)")
    print(f"[data] cache {train_ds.images.shape[1]}px -> global "
          f"{cfg.preproc.global_size}px + {cfg.preproc.n_crops} local crops "
          f"of {cfg.preproc.crop_size}px fed at {cfg.preproc.crop_input}px")
    if train_ds.crop_centres is None:
        print("[data] WARNING: no crops.npy in the cache; the local branch is "
              "falling back to a fixed tiling. Re-run 02_preprocess.py.")
    counts = train_ds.class_counts()
    print(f"[data] train grade counts = {counts.astype(int).tolist()}")

    labels = train_ds.labels()
    meta_idx = train_ds.meta_indices()
    # sized to the FULL cache, not the train-split count: `cache_row` (what
    # meta_idx/update_hardness/sampling_weights index by) is a global row
    # index assigned before the train/val/test split, so it ranges over the
    # whole cache, not 0..len(train subset)-1 - CachedEyePACS's own internal
    # `_hardness` buffer is already sized this way for the same reason.
    # indexed by cache_row, which has gaps whenever an image failed preprocessing, so size by the largest
    # row index, not by the number of rows that survived
    hard = HardExampleState.empty(int(train_ds.meta_full["cache_row"].max()) + 1)

    noise_extra = None
    if args.noise_weights:
        import pandas as _pd2
        _nw = _pd2.read_csv(args.noise_weights).set_index("image_id")["weight"]
        _full = train_ds.meta_full
        _rows = (_full["cache_row"].to_numpy() if "cache_row" in _full.columns
                 else np.arange(len(_full)))
        _pos = {int(r): i for i, r in enumerate(_rows)}
        _ids = _full["image_id"].astype(str).to_numpy()[[_pos[int(m)] for m in meta_idx]]
        noise_extra = np.array([float(_nw.get(i, 1.0)) for i in _ids], np.float64)
        print(f"[noise] {int((noise_extra < 1).sum())} of {len(noise_extra)} training "
              f"images down-weighted (min weight {noise_extra.min():.2f})")

    # stages may override the sampling exponent (s5_crt re-fits the head on balanced data)
    sampling_now = {"cfg": cfg.sampling}

    _units = None
    if cfg.r9 and cfg.r9["fellow"]:
        from dr.r9_extras import eye_units, PairedSampler, pair_batches
        _units = eye_units(train_ds)
        print(f"[r9] paired sampling: {len(_units)} patients, "
              f"{sum(len(u) == 2 for u in _units)} with both eyes in train", flush=True)

    def build_train_loader(seed: int | None = None):
        if _units is not None:
            from dr.sampling import sampling_weights
            _w = sampling_weights(labels, meta_idx, hard, sampling_now["cfg"], extra=noise_extra)
            sampler = PairedSampler(_units, _w, args.samples_per_epoch or len(labels), seed)
        else:
            sampler = make_sampler(labels, meta_idx, hard, sampling_now["cfg"],
                                   args.samples_per_epoch, seed=seed, extra=noise_extra)
        return DataLoader(train_ds, batch_size=cfg.train.batch_size,
                          sampler=sampler, num_workers=cfg.train.num_workers,
                          drop_last=True, pin_memory=(device.type == "cuda"),
                          prefetch_factor=(4 if cfg.train.num_workers > 0 else None),
                          persistent_workers=cfg.train.num_workers > 0,
                          worker_init_fn=seed_worker if cfg.train.num_workers > 0 else None)

    if _units is not None:
        # pair-preserving batches: a patient's two eyes always share a validation batch
        val_ld = DataLoader(val_ds, batch_sampler=pair_batches(val_ds, cfg.train.batch_size),
                            num_workers=cfg.train.num_workers, pin_memory=(device.type == "cuda"))
    else:
        val_ld = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False,
                            num_workers=cfg.train.num_workers,
                            pin_memory=(device.type == "cuda"))

    # ---- build model ----------------------------------------------------
    model = build_model(cfg).to(device)
    # plain attribute (not a parameter or buffer): never enters the state dict, starts empty on resume
    model.loss_queue = LossQueue(getattr(cfg.loss, "queue_size", 0))
    print(f"[A4] backbone: {cfg.backbone.name}")

    # ---- resume support ---------------------------------------------------
    # This run may be killed at any point (unattended machine, no guarantee it
    # stays on) - `checkpoint.pt` is written after every completed epoch (see
    # below) and, if present here, means a previous invocation of this exact
    # command got partway through. Everything the rest of setup would
    # otherwise compute (LoRA adapter injection via calibration, the
    # lesion-encoder transfer, the CORAL ladder prior-init) is instead
    # reconstructed deterministically from the checkpoint so model.state_dict()
    # loads onto an architecturally-identical model, and training picks up at
    # the next epoch instead of restarting stage 1 from scratch.
    ckpt_path = out_dir / "checkpoint.pt"
    resume = None
    if ckpt_path.exists():
        print(f"[resume] found {ckpt_path} - continuing the run instead of "
              "starting over")
        resume = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        from dr.modules.a4_backbone_lora import inject_lora
        inject_lora(model.backbone.vit, resume["gla_lora_ranks"], cfg.backbone)
        model.adapters_ready = True
        missing, unexpected = model.load_state_dict(resume["model"], strict=False)
        if missing or unexpected:
            print(f"[resume] WARNING: {len(missing)} missing / {len(unexpected)} "
                  "unexpected keys loading the checkpointed model - continuing "
                  "anyway, but double-check --backbone/--n-crops/etc. match the "
                  "original command")
        model.to(device)
        info = resume["gla_lora_info"]
        print(f"[resume] LoRA adapters reinjected from saved ranks "
              f"{resume['gla_lora_ranks']}; model weights restored")

    print(f"[A4] {model.backbone.status}")
    if not model.backbone.load_report.get("loaded"):
        print("[A4] WARNING: running WITHOUT real RETFound weights "
              f"({model.backbone.load_report.get('reason')})")

    if args.grad_checkpoint:
        model.backbone.vit.set_grad_checkpointing(True)
        print("[A4] gradient checkpointing ON for the backbone blocks")

    # ---- optional: transfer the lesion-pretrained MoE encoder -----------
    if resume is not None:
        print("[A3] resuming: lesion-encoder transfer (if any) is already "
              "reflected in the loaded checkpoint")
    elif args.lesion_encoder and Path(args.lesion_encoder).exists():
        sd = torch.load(args.lesion_encoder, map_location="cpu", weights_only=False)
        # The lesion experts are convolutional and backbone-independent, but the
        # MoE gate projects the *global* backbone feature, so its width follows
        # embed_dim (1024 for a ViT-Large, 384 for a ViT-Small).  strict=False
        # tolerates missing keys but not shape mismatches, so drop the entries
        # that cannot fit and report them rather than failing the whole transfer.
        tgt = model.moe.state_dict()
        src = {k: v for k, v in sd["moe"].items()
               if k in tgt and tgt[k].shape == v.shape}
        skipped = sorted(set(sd["moe"]) - set(src))
        missing, unexpected = model.moe.load_state_dict(src, strict=False)
        if skipped:
            print(f"[A3] {len(skipped)} tensor(s) not transferable to this "
                  f"backbone width, left at init: {skipped[:4]}"
                  f"{' ...' if len(skipped) > 4 else ''}")
        print(f"[A3] lesion encoder transferred from {args.lesion_encoder} "
              f"({len(src)} tensors; missing {len(missing)}, unexpected {len(unexpected)}; "
              f"pretrained on {sd.get('sources')}, "
              f"val Dice {sd.get('best_dice', float('nan')):.4f})")
    else:
        print("[A3] no lesion-pretrained encoder supplied; the experts start "
              "from scratch and are supervised by the morphological priors only")

    # ---- GLA-LoRA rank allocation ---------------------------------------
    if resume is not None:
        print(f"[A4] resuming: LoRA ranks already reinjected above, skipping "
              f"the calibration pass")
    else:
        calib_ld = DataLoader(train_ds, batch_size=min(args.calib_batch, len(train_ds)),
                              shuffle=True)
        calib_dev = torch.device(args.calib_device) if args.calib_device else device
        if calib_dev != device:
            model.to(calib_dev)
        calib = to_device(next(iter(calib_ld)), calib_dev)
        cimg = (calib["image"] - model.norm_mean) / model.norm_std
        print(f"[A4] calibrating GLA-LoRA importance on {cimg.shape[0]} images "
              f"at {cimg.shape[-1]}px (device {calib_dev})", flush=True)
        info = model.fit_adapters(cimg, calib["lesion_masks"])
        del calib, cimg
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
        model.to(device)
        print(f"[A4] GLA-LoRA importance S_l:  {info['importance_S']}")
        print(f"[A4]   gradient  G_l:          {info['grad_G']}")
        print(f"[A4]   lesion    L_l:          {info['lesion_L']}")
        print(f"[A4]   attention A_l:          {info['attn_A']}")
        print(f"[A4] allocated ranks:          {info['ranks']}")
        print(f"[A4] {info['n_at_max_rank']} blocks pinned to r_max; "
              f"{info['lora_params']:,} LoRA parameters")
        (out_dir / "gla_lora.json").write_text(json.dumps(info, indent=2))
        # per-block table (S_l/G_l/L_l/A_l/rank all have one entry per
        # transformer block) - the generic list/dict flattener in
        # dr.csv_export isn't the right shape for this one, so build it
        # directly rather than dumping the raw lists into single cells.
        save_csv_alongside(
            [{"block": i, "importance_S": s, "grad_G": g, "lesion_L": l_,
              "attn_A": a, "rank": r}
             for i, (s, g, l_, a, r) in enumerate(zip(
                 info["importance_S"], info["grad_G"], info["lesion_L"],
                 info["attn_A"], info["ranks"]))],
            out_dir / "gla_lora.json")

    counts_t = torch.as_tensor(counts)

    aux_source = None
    if args.aux_lesion_masks:
        aux_source = AuxLesionSource(args.aux_lesion_root, cfg, device)

    # ---- Objective 1 fix: seed the CORAL ladder at the training prior ----
    if resume is not None:
        print("[A6] resuming: CORAL ladder already reflects the loaded "
              "checkpoint's model state")
    elif cfg.train.init_ladder_from_prior:
        before = model.ordinal.thresholds().detach().cpu().numpy()
        after = model.init_ordinal_ladder_from_prior(counts_t).cpu().numpy()
        print(f"[A6] CORAL ladder re-initialised from the training class prior "
              f"(Objective 1 fix)")
        print(f"[A6]   b_k before (uniform init): {np.round(before, 4).tolist()}")
        print(f"[A6]   b_k after  (prior-matched): {np.round(after, 4).tolist()}")
    else:
        print("[A6] --no-init-ladder-from-prior: CORAL thresholds left at "
              "uniform initialisation")
    print(f"[A6] ordinal ladder trains at head_lr * {cfg.train.ladder_lr_mult:g} "
          f"(1.0 reproduces the old, effectively-frozen behaviour)")

    if resume is not None:
        history = resume["history"]
        best, best_epoch, stale = resume["best"], resume["best_epoch"], resume["stale"]
        epoch_global = resume["epoch_global"]
        rh = resume["hard"]
        hard = HardExampleState(rh["hardness"], rh["seen"], rh["boundary"], rh["lowconf"])
        torch.set_rng_state(resume["torch_rng_state"])
        if torch.cuda.is_available() and resume.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(resume["cuda_rng_state_all"])
        np.random.set_state(resume["numpy_rng_state"])
        resume_stage, resume_epoch_in_stage = resume["stage_idx"], resume["epoch_in_stage"]
        if cfg.r9 and resume.get("r9_global_size") and int(resume["r9_global_size"]) != cfg.preproc.global_size:
            print(f"[resume] R9: global view {cfg.preproc.global_size} -> {resume['r9_global_size']}px "
                  f"(as at the time of the checkpoint)")
            cfg.preproc.global_size = int(resume["r9_global_size"])
        # Present only on a mid-epoch checkpoint (see MID_EPOCH_CKPT_EVERY
        # below): the exact micro-batch step to resume at, plus the partial
        # epoch's running accumulators, so that epoch can pick up from where
        # it left off instead of being retrained from its own start.
        resume_mid_step = resume.get("resume_step")
        resume_mid_state = resume.get("mid_epoch_state")
        if resume_mid_step is not None:
            print(f"[resume] mid-epoch checkpoint found: will resume stage "
                  f"{resume_stage+1} epoch {resume_epoch_in_stage+2} at step "
                  f"{resume_mid_step} instead of retraining it from step 0")
        print(f"[resume] continuing after stage {resume_stage+1} epoch "
              f"{resume_epoch_in_stage+1} (global epoch {epoch_global}, "
              f"best score {best:.4f} at epoch {best_epoch})")
    else:
        history, best, best_epoch = [], -1.0, 0
        stale = 0
        epoch_global = 0
        resume_stage, resume_epoch_in_stage = -1, -1
        resume_mid_step, resume_mid_state = None, None
    resume_state_applied = resume is None
    resume_mid_applied = resume_mid_step is None
    t_start = time.time()
    stop = False
    budget_stop = False

    # Writes the same payload shape whether called at true epoch-end or from
    # mid-epoch (see MID_EPOCH_CKPT_EVERY below). `epoch_in_stage_value` is
    # the index of the last epoch this checkpoint should be treated as having
    # FULLY completed - passing `ep` at epoch-end means "epoch ep is done,
    # resume at ep+1"; passing `ep - 1` mid-epoch means "epoch ep is still
    # in progress, restart it from its own beginning on resume" while still
    # keeping the model/optimizer/scheduler weights this call captured, so a
    # restart mid-epoch loses only the time since the last periodic save
    # instead of the entire epoch. `history`/`best`/`best_epoch`/`stale`/
    # `hard` are only mutated after the full epoch's step loop finishes (see
    # below), so reading them here mid-epoch correctly captures the PREVIOUS
    # epoch's values, not a half-finished one.
    def write_checkpoint(epoch_in_stage_value: int,
                        resume_step: int | None = None) -> None:
        ckpt_payload = {
            "r9_global_size": int(cfg.preproc.global_size),
            "stage_idx": si, "epoch_in_stage": epoch_in_stage_value,
            "epoch_global": epoch_global,
            "model": model.state_dict(), "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "ema_shadow": ([s.detach().cpu() for s in ema.shadow]
                          if ema is not None else None),
            "gla_lora_ranks": info["ranks"], "gla_lora_info": info,
            "hard": {"hardness": hard.hardness, "seen": hard.seen,
                     "boundary": hard.boundary, "lowconf": hard.lowconf},
            "history": history, "best": best, "best_epoch": best_epoch,
            "stale": stale,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": (torch.cuda.get_rng_state_all()
                                   if torch.cuda.is_available() else None),
            "numpy_rng_state": np.random.get_state(),
            "args": vars(args),
            "resume_step": resume_step,
        }
        if resume_step is not None:
            # The in-progress epoch's running totals, so resuming can pick up
            # the accumulation instead of starting `agg`/`n_seen`/the mining
            # arrays over from zero - concatenated to one array per field
            # (np.concatenate on a single-element list restoring it is a
            # no-op, so the epoch-end mining call needs no special-casing).
            ckpt_payload["mid_epoch_state"] = {
                "agg": dict(agg), "n_seen": n_seen,
                "ep_idx": np.concatenate(ep_idx) if ep_idx else np.empty(0, np.int64),
                "ep_loss": np.concatenate(ep_loss) if ep_loss else np.empty(0, np.float32),
                "ep_pred": np.concatenate(ep_pred) if ep_pred else np.empty(0, np.int64),
                "ep_true": np.concatenate(ep_true) if ep_true else np.empty(0, np.int64),
                "ep_margin": np.concatenate(ep_margin) if ep_margin else np.empty(0, np.float32),
            }
        tmp_ckpt = out_dir / "checkpoint.pt.tmp"
        # A failed write (disk full, quota, antivirus lock, flaky network volume) must not
        # kill an unattended run: retry, and if it still fails keep training - the previous
        # checkpoint stays valid (os.replace only happens after a complete write) and
        # best.pt is saved separately. The only cost is a staler resume point.
        for attempt in range(3):
            try:
                torch.save(ckpt_payload, tmp_ckpt)
                os.replace(tmp_ckpt, ckpt_path)
                return True
            except (RuntimeError, OSError) as e:
                try:
                    tmp_ckpt.unlink(missing_ok=True)
                except OSError:
                    # still locked (antivirus / indexer on Windows): the next attempt overwrites it. Letting this
                    # escape would kill the run from inside the handler whose whole job is to keep it alive.
                    pass
                free = shutil.disk_usage(out_dir).free / 1e9
                print(f"[checkpoint] WARNING: write failed (attempt {attempt + 1}/3, "
                      f"{free:.1f} GB free): {type(e).__name__}: {e}", flush=True)
                time.sleep(5)
        else:
            print("[checkpoint] WARNING: giving up on this checkpoint; training continues. "
                  "Free disk space - a restart would resume from an OLDER checkpoint.", flush=True)
        return False

    # How often (in micro-batch steps, the same counter the progress print
    # uses) to checkpoint within an epoch. Lowered from 100 to 25 on
    # 2026-10-30: stage 4 (99.7% of the backbone trainable, batch-size 2 /
    # grad-accum 16 after repeated crashes/hangs at batch 4) is running at
    # roughly 12-20s/step instead of stage 3's ~2.7s/step, so a 100-step
    # window between saves (previously ~6 min worst case) now risks losing
    # up to ~30-50 min of an already-slow run. A save still costs well
    # under a second on this disk (~2.7GB checkpoint), so four times the
    # save frequency is still negligible against the per-step pace.
    MID_EPOCH_CKPT_EVERY = 25

    # --- paper bookkeeping: counts and parameter budgets as JSON ---------
    # (previously only printed to the console log, so they could not be quoted)
    try:
        import pandas as _pd
        _m = _pd.read_csv(Path(args.cache) / "meta.csv")
        _sum = {"total_images": int(len(_m)),
                "total_patients": int(_m["patient_id"].nunique()),
                "per_split": {}, "seed": int(cfg.train.seed),
                "sampling": {"power": cfg.sampling.power,
                             "class_weight_power": cfg.sampling.class_weight_power}}
        for _sp, _g in _m.groupby("split"):
            _c = _g["grade"].value_counts().reindex(range(5), fill_value=0).tolist()
            _sum["per_split"][_sp] = {"images": int(len(_g)),
                                      "patients": int(_g["patient_id"].nunique()),
                                      "grade_counts": [int(x) for x in _c]}
        _tc = _sum["per_split"].get("train", {}).get("grade_counts")
        if _tc and min(_tc) > 0:
            _sum["train_imbalance_ratio_max_to_min"] = max(_tc) / min(_tc)
            _sum["grade4_to_grade0_sampling_weight"] = (
                (_tc[4] / _tc[0]) ** cfg.sampling.power)
        (out_dir / "dataset_summary.json").write_text(json.dumps(_sum, indent=2))
    except Exception as _e:                                    # noqa: BLE001
        print(f"[summary] dataset_summary.json not written: {_e}")
    _psum_path = out_dir / "param_summary.json"
    try:
        param_log = json.loads(_psum_path.read_text()) if _psum_path.exists() else {}
    except Exception:                                          # noqa: BLE001
        param_log = {}
    param_log["backbone_params"] = int(sum(p.numel() for p in model.backbone.parameters()))
    param_log["model_total_params"] = int(sum(p.numel() for p in model.parameters()))
    param_log["retfound_load_report"] = {
        k: v for k, v in getattr(model.backbone, "load_report", {}).items()
        if k in ("loaded", "path", "matched_tensors", "checkpoint_tensors",
                 "missing_keys", "unexpected_keys", "backbone_coverage")}

    r8_window: dict = {}
    _wpath = out_dir / "r8_window.pt"
    if resume is not None and _wpath.exists():
        # A16 fix: the 3-epoch selection window survives a restart (stored fp16 on disk, fp32 in memory)
        _w = torch.load(_wpath, map_location="cpu", weights_only=False)
        r8_window.update({"stage": _w["stage"],
                          "items": [(e, sc, {k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
                                    for e, sc, sd in _w["items"]]})
        print(f"[resume] selection window restored: epochs {[w[0] for w in r8_window['items']]} ({_w['stage']})")
    gate = None
    gate_used = 0
    if cfg.r9 and cfg.r9.get("gate_ref"):
        from dr.r9_extras import R8Reference
        gate = R8Reference(Path(cfg.r9["gate_ref"]))
        _rj = out_dir / "rejected_epochs.csv"
        gate_used = max(0, len(_rj.read_text().splitlines()) - 1) if _rj.exists() else 0
        print(f"[r9] must-beat-R8 gate on: {len(gate.t)} reference epochs from {cfg.r9['gate_ref']} | "
              f"retries <= {args.r9_max_retries}/epoch, <= {args.r9_max_retries_run}/run "
              f"({gate_used} used so far)", flush=True)
    for si, stage in enumerate(cfg.train.stages):
        is_crt = getattr(stage, "sampling_power", None) is not None
        if stop and is_crt and not budget_stop:
            # an early stop ends the main schedule, not the head re-training that follows it
            print(f"[stage {si+1}] early stop earlier in the run - still running {stage.name}")
            stop = False
        if stop:
            break
        if resume is not None and si < resume_stage:
            continue   # fully completed in a previous run of this command
        if is_crt:
            sampling_now["cfg"] = dataclasses.replace(cfg.sampling, power=stage.sampling_power)
            if (out_dir / "best.pt").exists() and not (resume is not None and si == resume_stage):
                # head re-training starts from the best checkpoint, not the last epoch
                _ck = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
                model.load_state_dict(_ck["model"])
                print(f"[stage {si+1}] {stage.name}: loaded best checkpoint (epoch "
                      f"{_ck.get('epoch')}); class-balanced sampling power "
                      f"{stage.sampling_power}")
            if cfg.r9 and "_ck" in locals() and isinstance(_ck.get("config"), dict) and "preproc" in _ck["config"]:
                _gs = int(getattr(_ck["config"]["preproc"], "global_size", cfg.preproc.global_size))
                if _gs != cfg.preproc.global_size:
                    print(f"[r9] {stage.name}: global view {cfg.preproc.global_size} -> {_gs}px "
                          f"(the resolution the loaded checkpoint was trained at)", flush=True)
                    cfg.preproc.global_size = _gs
        else:
            sampling_now["cfg"] = cfg.sampling
        if cfg.r9 and si == 3:
            if cfg.r9.get("s4_from_best") and (out_dir / "best.pt").exists() \
                    and not (resume is not None and si == resume_stage):
                _ck4 = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
                model.load_state_dict(_ck4["model"])
                print(f"[r9] {stage.name}: starting from best.pt (epoch {_ck4.get('epoch')}, "
                      f"window {_ck4.get('window_epochs')}, score {_ck4.get('score')})", flush=True)
                del _ck4
        if cfg.r9 and cfg.r9.get("s4_global") and si == 3:
            if cfg.preproc.global_size != int(cfg.r9["s4_global"]):
                print(f"[r9] {stage.name}: global view {cfg.preproc.global_size} -> {cfg.r9['s4_global']}px "
                      f"(FixRes-style higher-resolution stage)", flush=True)
                cfg.preproc.global_size = int(cfg.r9["s4_global"])
        gi = model.set_stage(stage)
        _dp_on, _dp_sched = apply_drop_path_to_trained_blocks(model)
        if _dp_sched:
            print(f"  drop-path active on {_dp_on}/{_dp_sched} scheduled blocks (trained blocks only)")
        pr = model.param_report()
        print(f"\n{'='*70}\n[stage {si+1}/{len(cfg.train.stages)}] {stage.name} "
              f"| {stage.epochs} epochs")
        print(f"  A2 ALPP {'trainable' if gi.get('alpp_trainable') else 'frozen (avoids a full-depth backward)'}")
        print(f"  unfrozen blocks {gi['backbone']['unfrozen_blocks']}"
              f"/{gi['backbone']['total_blocks']}, LoRA "
              f"{'on' if gi['backbone']['lora_trainable'] else 'off'}")
        print(f"  LRs: head {stage.head_lr:.1e} | ladder "
              f"{stage.head_lr * cfg.train.ladder_lr_mult:.1e} | "
              f"lora {stage.lora_lr:.1e} | backbone {stage.backbone_lr:.1e} | layer decay "
              f"{stage.layer_decay if stage.layer_decay is not None else cfg.train.layer_decay}")
        print(f"  trainable {pr['trainable_params']:,} / {pr['total_params']:,} "
              f"({pr['trainable_pct']}%)\n{'='*70}", flush=True)
        param_log[stage.name] = {
            "epochs": stage.epochs, "trainable_params": pr["trainable_params"],
            "total_params": pr["total_params"], "trainable_pct": pr["trainable_pct"],
            "unfrozen_blocks": gi["backbone"]["unfrozen_blocks"],
            "total_blocks": gi["backbone"]["total_blocks"],
            "lora_trainable": bool(gi["backbone"]["lora_trainable"]),
            "lr": {"head": stage.head_lr,
                   "ladder": stage.head_lr * cfg.train.ladder_lr_mult,
                   "lora": stage.lora_lr, "backbone": stage.backbone_lr}}
        _psum_path.write_text(json.dumps(param_log, indent=2, default=float))

        groups = model.optimizer_param_groups(stage, cfg.train.weight_decay,
                                              cfg.train.ladder_lr_mult,
                                              layer_decay=(stage.layer_decay if stage.layer_decay is not None
                                                           else cfg.train.layer_decay))
        if not groups:
            print("  nothing trainable in this stage, skipping")
            continue
        opt = torch.optim.AdamW(groups)
        corrections = bool(getattr(stage, "corrections", False))
        swa_on = corrections or bool(cfg.r9 and cfg.r9.get("swa_stage") == stage.name)
        w_kd = (float(cfg.r9["kd_weight"][si]) if (cfg.r9 and cfg.r9.get("teacher")
                                                  and si < len(cfg.r9["kd_weight"])) else 0.0)
        if cfg.r9:
            print(f"  [r9] distillation weight {w_kd} | weight averaging {'on' if swa_on else 'off'} | "
                  f"global {cfg.preproc.global_size}px | sampling power {sampling_now['cfg'].power}", flush=True)
        # set BEFORE the loader is built: each epoch's DataLoader forks fresh workers from train_ds
        _r8 = getattr(cfg, "r8", None) or {}
        _rfs = int(_r8.get("robust_from_stage", 0))
        train_ds.robust_aug = corrections or (_rfs > 0 and _rfs <= si + 1 <= 4)
        w_under = cfg.correct.w_undergrade if corrections else (
            float(_r8.get("under_main", 0.0)) if (si + 1) in _r8.get("under_stages", []) else 0.0)
        if not corrections and (train_ds.robust_aug or w_under > 0):
            print(f"  [r8] robustness augmentation {'on' if train_ds.robust_aug else 'off'} | "
                  f"under-grading weight {w_under}", flush=True)
        if corrections:
            cc = cfg.correct
            print(f"  [corrections] colour temp +-{cc.color_temp} gamma {cc.gamma_range} (p {cc.color_p}) | "
                  f"JPEG q{cc.jpeg_quality} p {cc.jpeg_p} | noise {cc.noise_sigma} p {cc.noise_p} | "
                  f"blur {cc.blur_sigma} p {cc.blur_p} | under-grading weight {w_under} | "
                  f"weight averaging from stage epoch {cc.swa_start}", flush=True)
        # Seeded by the global epoch count (unique per real epoch across the
        # whole run) so this epoch's realised sample order is reproducible
        # from that seed alone on resume - see build_train_loader/make_sampler.
        train_ld = build_train_loader(seed=cfg.train.seed + epoch_global)
        steps = max(1, len(train_ld) * stage.epochs // max(cfg.train.grad_accum, 1))
        warm = max(1, int(steps * cfg.train.warmup_frac))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else
            0.5 * (1 + np.cos(np.pi * (s - warm) / max(steps - warm, 1))))
        params = [p for g in groups for p in g["params"]]
        amp_enabled, amp_dtype, scaler = make_amp(cfg, device)
        ema = EMA(params, cfg.train.ema_decay) if cfg.train.ema_decay > 0 else None

        start_epoch = 0
        if resume is not None and si == resume_stage and not resume_state_applied:
            # a hand-built checkpoint may carry no optimizer state (e.g. to start the next
            # stage fresh from given weights); a normal resume always has both
            if resume.get("optimizer") is not None:
                opt.load_state_dict(resume["optimizer"])
            if resume.get("scheduler") is not None:
                sched.load_state_dict(resume["scheduler"])
            if ema is not None and resume.get("ema_shadow") is not None:
                ema.shadow = [s.to(device) for s in resume["ema_shadow"]]
            start_epoch = resume_epoch_in_stage + 1
            resume_state_applied = True
            print(f"[resume] optimizer/scheduler/EMA state restored for stage "
                  f"{si+1}; continuing at epoch {start_epoch+1}/{stage.epochs}")

        if start_epoch == 0:
            # Patience is a per-stage budget, not a whole-run one. `best`/
            # `best_epoch` stay global on purpose (best.pt must always be the
            # single best checkpoint across the entire run), but `stale` was
            # ALSO carrying over uninterrupted across stage boundaries - so a
            # new stage that just unfroze more backbone (the whole point of
            # which is to try to beat a plateau the previous stage got stuck
            # at) inherited however little patience-budget the previous stage
            # had left, sometimes as little as one epoch. That's exactly what
            # killed this run: stage 2 plateaued for its last 7 epochs, so
            # stage 3 opened with only 1 epoch of slack before the global
            # patience(8) ran out - triggering "early stop" one epoch into a
            # 14-epoch stage that never got a real chance. Resetting here
            # gives every stage its own full `patience`-epoch window to
            # either beat the global best or be judged to have plateaued.
            if stale:
                print(f"[stage {si+1}] resetting patience counter (was {stale} "
                      f"epochs stale from the previous stage) - this stage "
                      f"gets its own {cfg.train.patience}-epoch budget")
            stale = 0

        # ---- correction stage bookkeeping: best epoch of THIS stage + running weight average ----
        # best_<stage>.pt keeps the stage's own best epoch even when it does not beat the global
        # best (so the corrections can be evaluated either way); the average is persisted every
        # epoch so a resume mid-stage continues it instead of restarting it.
        swa_path = out_dir / f"swa_state_{stage.name}.pt"
        swa_state, swa_n = None, 0
        stage_best = -float("inf")
        if swa_on:
            stage_best = max((h["selection_score"] for h in history
                              if h.get("stage") == stage.name and np.isfinite(h["selection_score"])),
                             default=-float("inf"))
            if start_epoch > 0 and swa_path.exists():
                _sw = torch.load(swa_path, map_location="cpu", weights_only=False)
                swa_state, swa_n = _sw["state"], int(_sw["n"])
                print(f"[resume] weight average restored ({swa_n} epochs averaged so far)")

        ep, _attempt, _fail_best = start_epoch - 1, 0, None
        while True:
            if _attempt == 0:
                ep += 1
                _fail_best = None
            if ep >= stage.epochs:
                break
            _snap0 = _r9_snapshot(model, opt, sched, scaler, ema, hard) if gate is not None else None
            progress = (ep + 1) / max(stage.epochs, 1)
            w_xai = xai_weight_for_stage(cfg.xai, si, progress)
            model.train()
            skip_to_step = 0
            if (ep == start_epoch and resume_mid_step is not None
                    and not resume_mid_applied):
                # This exact epoch was interrupted partway through and
                # checkpointed mid-epoch (see MID_EPOCH_CKPT_EVERY) - restore
                # its running totals instead of starting them at zero, and
                # fast-forward the step loop below to where it left off.
                # train_ld was rebuilt just above with the SAME seed used the
                # first time this epoch ran, so the realised sample order -
                # and therefore which step index means what - is identical.
                ms = resume_mid_state
                agg = dict(ms["agg"])
                n_seen = ms["n_seen"]
                ep_idx = [ms["ep_idx"]]
                ep_loss = [ms["ep_loss"]]
                ep_pred = [ms["ep_pred"]]
                ep_true = [ms["ep_true"]]
                ep_margin = [ms["ep_margin"]]
                skip_to_step = resume_mid_step
                resume_mid_applied = True
                print(f"[resume] re-entering stage {si+1} epoch {ep+1} at "
                      f"step {skip_to_step}/{len(train_ld)} ({n_seen} images "
                      f"already accounted for this epoch)")
            else:
                agg = {k: 0.0 for k in ("total", "ord", "hier", "bnd", "con",
                                        "les", "pa", "cbf", "xai", "aux_les", "aux_xai")}
                n_seen = 0
                ep_idx, ep_loss, ep_pred, ep_true, ep_margin = [], [], [], [], []
            t0 = time.time()
            opt.zero_grad(set_to_none=True)

            for step, batch in enumerate(train_ld):
                if step < skip_to_step:
                    # Already trained in a previous run of this exact epoch -
                    # its contribution to agg/mining/n_seen was restored
                    # above, so only the (comparatively cheap) data loading
                    # for this index needs to happen here, not the forward/
                    # backward pass, to keep the realised sample sequence
                    # aligned with the original pass through this epoch.
                    if (step + 1) % 250 == 0:
                        print(f"  s{si+1}e{ep+1} fast-forwarding, skipped "
                              f"{step+1}/{skip_to_step} already-trained steps",
                              flush=True)
                    continue
                b = to_device(batch, device)
                try:
                    with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                        enabled=amp_enabled):
                        out = model(model_inputs(b))
                        y = b["grade"]
                        total, terms, per_sample = compute_losses(
                            out, b, cfg, counts_t, w_xai, model, w_under=w_under, w_kd=w_kd)

                    scaled = total / cfg.train.grad_accum
                    if scaler.is_enabled():
                        scaler.scale(scaled).backward()
                    else:
                        scaled.backward()

                    aux_les_val = aux_xai_val = 0.0
                    if aux_source is not None and step % args.aux_lesion_every == 0:
                        aux_batch = aux_source.next_batch(args.aux_lesion_batch,
                                                          cfg.moe.mask_size)
                        if aux_batch is not None:
                            ab, a_targets, a_valid = aux_batch
                            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                                enabled=amp_enabled):
                                aux_out = model(model_inputs(ab))
                                a_les = lesion_supervision_loss(
                                    aux_out["moe"], a_targets,
                                    (a_targets.amax((2, 3)) > 0.5).float(), valid=a_valid)
                                a_xai = attribution_consistency_loss(
                                    aux_out["attribution"],
                                    a_targets * a_valid.view(*a_valid.shape, 1, 1))
                                aux_total = args.aux_lesion_weight * (a_les + a_xai)
                            aux_scaled = aux_total / cfg.train.grad_accum
                            if scaler.is_enabled():
                                scaler.scale(aux_scaled).backward()
                            else:
                                aux_scaled.backward()
                            aux_les_val, aux_xai_val = float(a_les), float(a_xai)
                except RuntimeError as e:
                    # Stage 4 (99.7% of the backbone trainable) runs this
                    # 8GB card right at its memory ceiling - the deterministic
                    # per-epoch sample order means an unusually
                    # memory-hungry batch (e.g. several large lesion masks
                    # at once) fails at the same step on every retry,
                    # crashing the whole process and losing everything back
                    # to the last mid-epoch checkpoint. Dropping just that
                    # one batch and freeing the allocator's cache costs far
                    # less than that.
                    if "out of memory" not in str(e).lower():
                        raise
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    print(f"  s{si+1}e{ep+1} step {step}/{len(train_ld)} "
                          f"OOM on this batch - skipped, cache cleared, "
                          f"continuing", flush=True)
                    continue

                if (step + 1) % cfg.train.grad_accum == 0:
                    if scaler.is_enabled():
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
                        opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    if ema is not None:
                        ema.update()

                bs = y.shape[0]; n_seen += bs
                # Every .item()/.cpu() call below is its own CPU<->GPU sync
                # point - the CPU stops and waits for everything queued on
                # the GPU so far. The original code made ~13 of these EVERY
                # step (one per loss term, plus one per per-sample tracking
                # array), which serialises what should overlap and was
                # measured producing exactly the "GPU bursts to 99% then
                # sits at 0%" pattern rather than genuine compute-bound
                # utilisation. Batching every scalar into one tensor and
                # every per-sample array into one tensor, then transferring
                # each with a single .cpu() call, cuts that to 2 syncs per
                # step - same values, same order, just fetched together.
                term_keys = list(terms.keys())
                scalar_stack = torch.stack(
                    [total.detach()] + [terms[k].detach() for k in term_keys])
                scalar_vals = scalar_stack.cpu().numpy()
                agg["total"] += float(scalar_vals[0]) * bs
                # terms carries "dqk" whenever cfg.loss.use_dqk_loss (True by
                # default) and "dafa" whenever a batch carries a domain label
                # - neither is in agg's fixed initial key set, so accumulate
                # with .get() rather than assuming every key was preseeded.
                for k, v in zip(term_keys, scalar_vals[1:]):
                    agg[k] = agg.get(k, 0.0) + float(v) * bs
                agg["aux_les"] += aux_les_val * bs
                agg["aux_xai"] += aux_xai_val * bs

                with torch.no_grad():
                    p = out["ordinal"].class_probs
                    top2 = p.topk(2, dim=1).values
                    margin_t = top2[:, 0] - top2[:, 1]
                    # same rank decode as evaluation/selection: argmax of the CORAL categorical
                    # cannot reach the interior grades when threshold gaps are small, so the
                    # miner's "adjacent-class error" signal would otherwise be measured on a
                    # predictor that is never used
                    pred_t = coral_decode(out["ordinal"].cum_probs)
                    # per_sample/margin are float, cache_row/pred/y are long -
                    # stacking needs one common dtype; float32 represents
                    # every value here (grades 0-4, cache rows < 2^24)
                    # exactly, so casting to int64 back on the CPU side after
                    # the transfer recovers the originals bit-for-bit.
                    per_sample_stack = torch.stack([
                        b["cache_row"].to(per_sample.dtype), per_sample,
                        pred_t.to(per_sample.dtype), margin_t,
                        y.to(per_sample.dtype)])
                idx_np, loss_np, pred_np, margin_np, true_np = per_sample_stack.cpu().numpy()
                ep_idx.append(idx_np.astype(np.int64))
                ep_loss.append(loss_np)
                ep_pred.append(pred_np.astype(np.int64))
                ep_margin.append(margin_np)
                ep_true.append(true_np.astype(np.int64))

                if step % 25 == 0:
                    el = time.time() - t0
                    aux_str = (f" aux_les {agg['aux_les']/n_seen:.3f} "
                              f"aux_xai {agg['aux_xai']/n_seen:.3f}"
                              if aux_source is not None else "")
                    print(f"  s{si+1}e{ep+1} step {step}/{len(train_ld)} "
                          f"loss={agg['total']/n_seen:.4f} "
                          f"(ord {agg['ord']/n_seen:.3f} hier {agg['hier']/n_seen:.3f} "
                          f"bnd {agg['bnd']/n_seen:.3f} con {agg['con']/n_seen:.3f} "
                          f"les {agg['les']/n_seen:.3f} pa {agg['pa']/n_seen:.3f} "
                          f"xai {agg['xai']/n_seen:.3f}@{w_xai:.3f}{aux_str}) "
                          f"{n_seen/max(el,1e-6):.2f} img/s", flush=True)

                if (step + 1) % MID_EPOCH_CKPT_EVERY == 0:
                    # epoch `ep` itself isn't done yet - resume must re-enter
                    # it rather than start the next one, so this reports ep-1
                    # (the last FULLY completed epoch) as still the resume
                    # point, while the weights/optimizer/scheduler state and
                    # resume_step captured here let it pick back up at step+1
                    # instead of redoing the epoch from its own start.
                    saved = write_checkpoint(ep - 1, resume_step=step + 1)
                    print(f"           [checkpoint] stage {si+1} epoch {ep+1} "
                          f"step {step+1}/{len(train_ld)} "
                          + (f"saved (mid-epoch, resumable at this exact step) -> {ckpt_path}" if saved
                             else "NOT SAVED (see the warning above)"),
                          flush=True)

            # ---- hard-example mining -------------------------------------
            if not ep_idx:
                raise RuntimeError(
                    f"stage {si+1} epoch {ep+1}: every training step was skipped "
                    f"(OOM) - nothing was learned. Re-run with --grad-checkpoint "
                    f"and/or a smaller --bs with larger --accum.")
            update_hardness(hard, np.concatenate(ep_idx), np.concatenate(ep_loss),
                            np.concatenate(ep_pred), np.concatenate(ep_true),
                            np.concatenate(ep_margin), cfg.sampling)
            mr = mining_report(hard, labels, meta_idx)
            # what the model ACTUALLY saw this epoch, after sampler + mining + noise weights:
            # the only way to tell whether the stacked re-balancing mechanisms over- or
            # under-correct (compare with the class mix of the train split)
            _seen_y = np.concatenate(ep_true)
            _frac = np.bincount(_seen_y, minlength=cfg.head.n_grades) / max(len(_seen_y), 1)
            _nat = np.asarray(counts, np.float64) / max(float(np.sum(counts)), 1.0)
            mr.update({f"sampled_frac_grade_{g}": float(_frac[g]) for g in range(cfg.head.n_grades)})
            print(f"  [sampling] realised class mix this epoch {np.round(_frac, 3).tolist()} "
                  f"vs train split {np.round(_nat, 3).tolist()}", flush=True)
            train_ld = build_train_loader(seed=cfg.train.seed + epoch_global)

            vm, vprob, vyy, _ = evaluate_split(model, val_ld, device,
                                               cfg.head.n_grades, args.decode,
                                               amp_enabled, amp_dtype)
            used_ema = False
            if ema is not None:
                # Evaluate the EMA-averaged weights too, and use whichever
                # is better for this epoch's selection score - the raw
                # weights are what continue training either way.
                backup = ema.swap_in()
                vm_ema, vprob_ema, vyy_ema, _ = evaluate_split(
                    model, val_ld, device, cfg.head.n_grades, args.decode,
                    amp_enabled, amp_dtype)
                ema.swap_out(backup)
                # screening_selection_score returns a dict ({"score": ..., "cleared": ...,
                # "npv": ..., ...}), not a bare number - comparing the dicts
                # themselves crashes with TypeError; the "score" field is the
                # actual scalar selection criterion.
                scr_raw = screening_selection_score(vyy, vprob, cfg.screening)
                scr_ema = screening_selection_score(vyy_ema, vprob_ema, cfg.screening)
                if scr_ema["score"] >= scr_raw["score"]:
                    vm, vprob, vyy, used_ema = vm_ema, vprob_ema, vyy_ema, True
                    print(f"  [ema] using EMA weights for this epoch's "
                          f"selection ({scr_ema['score']:.4f} >= {scr_raw['score']:.4f} raw)")
            scr = screening_selection_score(vyy, vprob, cfg.screening)
            vm.update({f"screen_{k}": v for k, v in scr.items()})
            if cfg.train.select_objective == "screening":
                score = scr["score"]
            else:
                score = selection_score(vm, cfg.train.select_weights,
                                        cfg.train.minority_grades)
            gate_note = ""
            if gate is not None:
                _tgt = gate.target(stage.name, ep + 1)
                if _tgt is not None:
                    _ok = bool(np.isfinite(score) and score > _tgt)
                    print(f"           [gate] R8 {stage.name} e{ep+1} = {_tgt:.4f} | R9 attempt {_attempt+1} = "
                          f"{score:.4f} -> {'BEATS R8' if _ok else 'below R8'}", flush=True)
                    if not _ok:
                        _r9_log_reject(out_dir, stage.name, ep + 1, epoch_global + 1, _attempt + 1, score, _tgt, vm)
                        gate_used += 1
                        if _fail_best is None or score > _fail_best["score"]:
                            _fail_best = {"snap": _r9_snapshot(model, opt, sched, scaler, ema, hard),
                                          "score": score, "vm": vm, "vprob": vprob, "vyy": vyy, "scr": scr,
                                          "used_ema": used_ema, "agg": dict(agg), "n_seen": n_seen, "mr": mr,
                                          "sec": time.time() - t0, "attempt": _attempt + 1}
                        if _attempt < args.r9_max_retries and gate_used <= args.r9_max_retries_run:
                            _r9_restore(_snap0, model, opt, sched, scaler, ema, hard)
                            _attempt += 1
                            train_ld = build_train_loader(seed=cfg.train.seed + epoch_global + 7919 * _attempt)
                            print(f"           [gate] epoch rejected and rolled back; retry {_attempt}/"
                                  f"{args.r9_max_retries} (run total {gate_used}/{args.r9_max_retries_run})", flush=True)
                            continue
                        # out of retries: keep the BEST attempt, flagged in the history
                        fb = _fail_best
                        if fb["attempt"] != _attempt + 1:
                            _r9_restore(fb["snap"], model, opt, sched, scaler, ema, hard)
                        score, vm, vprob, vyy, scr, used_ema = (fb["score"], fb["vm"], fb["vprob"], fb["vyy"],
                                                                fb["scr"], fb["used_ema"])
                        agg, n_seen, mr, t0 = fb["agg"], fb["n_seen"], fb["mr"], time.time() - fb["sec"]
                        train_ld = build_train_loader(seed=cfg.train.seed + epoch_global + 1)
                        gate_note = f"below_r8_kept_best_of_{_attempt+1}"
                        print(f"           [gate] retries used up - keeping the best attempt "
                              f"(#{fb['attempt']}, score {score:.4f}) and moving on", flush=True)
                    else:
                        gate_note = f"beat_r8_attempt_{_attempt+1}"
            _attempt = 0
            _fail_best = None
            del _snap0
            epoch_global += 1
            rec = {"epoch": epoch_global, "stage": stage.name, "stage_epoch": ep + 1,
                   **({"r9_gate": gate_note, "r8_target": gate.target(stage.name, ep + 1)} if gate is not None else {}),
                   "lambda_xai": w_xai,
                   "train_loss": agg["total"] / max(n_seen, 1),
                   "epoch_sec": round(time.time() - t0, 1),
                   "selection_score": score,
                   **({"learned_loss_weights": model.loss_weighting.as_dict()}
                      if getattr(model, "loss_weighting", None) is not None else {}),
                   **{f"train_{k}": agg[k] / max(n_seen, 1) for k in agg if k != "total"},
                   **{f"val_{k}": v for k, v in vm.items()},
                   **{f"mine_{k}": v for k, v in mr.items()}}
            history.append(rec)
            history_path = out_dir / "history.json"
            history_path.write_text(json.dumps(history, indent=2))
            save_csv_alongside(history, history_path)

            rec_min = np.nanmean([vm[f"recall_grade_{g}"]
                                  for g in cfg.train.minority_grades])
            print(f"[{stage.name} e{ep+1}] loss={rec['train_loss']:.4f} "
                  f"| QWK {vm['quadratic_weighted_kappa']:.4f} "
                  f"F1 {vm['f1_macro']:.4f} minRec {rec_min:.4f} "
                  f"| score {score:.4f} | acc {vm['accuracy']:.4f} "
                  f"refAUC {vm['auc_referable_dr']:.4f} ({rec['epoch_sec']}s)")
            print(f"           screening: cleared {scr['cleared']*100:5.1f}% "
                  f"at NPV {scr['npv']:.4f} (target {cfg.screening.npv_target}, "
                  f"{'MET' if scr['constraint_met'] else 'NOT MET'}) "
                  f"| thr {scr['threshold']:.3f} missed {scr['missed']} "
                  f"| STDR AUC {scr['auc']:.4f}")
            print(f"           per-grade recall "
                  f"{[round(vm[f'recall_grade_{g}'], 3) for g in range(5)]} "
                  f"| miner p90 H {mr['p90_hardness']:.2f} "
                  f"boundary {mr['boundary_rate']:.2f}", flush=True)

            # R8 --select-smooth N: keep the evaluated weights of the last N epochs of THIS stage,
            # select on their mean score, and save the average of those weights (winner's-curse fix)
            _N = int((getattr(cfg, "r8", None) or {}).get("select_smooth", 1))
            sel = score
            if _N > 1:
                if r8_window.get("stage") != stage.name:
                    r8_window.clear(); r8_window.update({"stage": stage.name, "items": []})
                _bk = ema.swap_in() if (ema is not None and used_ema) else None
                _snap = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                if _bk is not None:
                    ema.swap_out(_bk)
                r8_window["items"].append((epoch_global, float(score), _snap))
                if os.environ.get("R8_DEBUG_WINDOW_DIR"):          # test A17 only
                    torch.save(_snap, Path(os.environ["R8_DEBUG_WINDOW_DIR"]) / f"snap_e{epoch_global}.pt")
                r8_window["items"] = r8_window["items"][-_N:]
                _tmpw = out_dir / "r8_window.pt.tmp"
                torch.save({"stage": r8_window["stage"],
                            "items": [(e, sc, {k: v.half() if v.is_floating_point() else v for k, v in sd.items()})
                                      for e, sc, sd in r8_window["items"]]}, _tmpw)
                os.replace(_tmpw, _wpath)
                sel = (float(np.mean([w[1] for w in r8_window["items"]]))
                       if len(r8_window["items"]) == _N and np.isfinite(score) else -float("inf"))
                rec["selection_score_smoothed"] = sel
                history_path.write_text(json.dumps(history, indent=2))
                save_csv_alongside(history, history_path)
                print(f"           [r8] {_N}-epoch mean score "
                      f"{sel:.4f}" if np.isfinite(sel) else f"           [r8] window filling "
                      f"({len(r8_window['items'])}/{_N})")
            if (cfg.r9 and cfg.r9.get("s5_guard") and is_crt
                    and vm.get("recall_grade_0", 1.0) < float(cfg.r9["s5_guard"])):
                print(f"           [r9] S5 guard: G0 recall {vm.get('recall_grade_0'):.3f} < "
                      f"{cfg.r9['s5_guard']} - not eligible for best.pt", flush=True)
                sel = -float("inf")
            if np.isfinite(sel) and sel > best:
                best, best_epoch, stale = sel, epoch_global, 0
                if _N > 1:
                    items = r8_window["items"]
                    ref_sd = model.state_dict()
                    avg = {}
                    for k in items[0][2]:
                        if ref_sd[k].is_floating_point():
                            avg[k] = (sum(w[2][k] for w in items) / len(items)).to(ref_sd[k].dtype)
                        else:
                            avg[k] = items[-1][2][k].to(ref_sd[k].dtype)
                    torch.save({"model": avg, "config": cfg.__dict__, "gla_lora": info,
                                "epoch": epoch_global, "stage": stage.name, "val": vm, "score": sel,
                                "ema": used_ema, "window_epochs": [w[0] for w in items],
                                "window_scores": [w[1] for w in items]}, out_dir / "best.pt")
                    print(f"           saved new best: average of epochs {[w[0] for w in items]} "
                          f"(mean score {sel:.4f})")
                else:
                    # if EMA weights are what earned this score, the checkpoint
                    # must actually contain them - swap in only for the save
                    save_backup = ema.swap_in() if (ema is not None and used_ema) else None
                    torch.save({"model": model.state_dict(), "config": cfg.__dict__,
                                "gla_lora": info, "epoch": epoch_global,
                                "stage": stage.name, "val": vm, "score": score,
                                "ema": used_ema},
                               out_dir / "best.pt")
                    if save_backup is not None:
                        ema.swap_out(save_backup)
                    print(f"           saved new best (score {best:.4f}"
                          f"{', EMA weights' if used_ema else ''})")
            elif not np.isfinite(sel) and _N > 1:
                pass                     # window still filling at the start of a stage: not a stale epoch
            else:
                stale += 1
                if stale >= cfg.train.patience:
                    print(f"           early stop: {stale} epochs without gain")
                    stop = True

            if swa_on:
                if np.isfinite(score) and score > stage_best:
                    stage_best = score
                    sb = ema.swap_in() if (ema is not None and used_ema) else None
                    torch.save({"model": model.state_dict(), "config": cfg.__dict__,
                                "gla_lora": info, "epoch": epoch_global,
                                "stage": stage.name, "val": vm, "score": score,
                                "ema": used_ema}, out_dir / f"best_{stage.name}.pt")
                    if sb is not None:
                        ema.swap_out(sb)
                    print(f"           saved best of {stage.name} (score {score:.4f}) -> "
                          f"best_{stage.name}.pt")
                if ep + 1 >= cfg.correct.swa_start:
                    # uniform running mean of the raw end-of-epoch weights (float tensors only;
                    # integer buffers such as BatchNorm's num_batches_tracked keep the last value)
                    sd = model.state_dict()
                    swa_n += 1
                    if swa_state is None:
                        swa_state = {k: v.detach().float().cpu().clone() for k, v in sd.items()}
                    else:
                        for k, v in sd.items():
                            if v.is_floating_point():
                                swa_state[k] += (v.detach().float().cpu() - swa_state[k]) / swa_n
                            else:
                                swa_state[k] = v.detach().cpu().clone()
                    torch.save({"n": swa_n, "state": swa_state}, swa_path)
                    print(f"           weight average updated ({swa_n} epochs)")

            # ---- checkpoint: written after EVERY epoch (not just new-best
            # epochs) so an unattended machine that shuts down mid-run never
            # loses more than the epoch in progress - re-running the exact
            # same command picks up right after this point instead of
            # restarting stage 1. Written to a temp file + atomic rename so a
            # shutdown mid-write can't corrupt the one checkpoint a resume
            # depends on. (The mid-epoch call above uses the same helper with
            # ep-1 while this one - now that history/best/stale above already
            # reflect epoch `ep` itself - correctly passes ep.)
            saved = write_checkpoint(ep)
            print(f"           [checkpoint] stage {si+1} epoch {ep+1} "
                  + (f"saved -> {ckpt_path}" if saved else "NOT SAVED (see the warning above)"))

            if stop:
                break

            if args.time_budget_min and (time.time() - t_start) / 60 > args.time_budget_min:
                print(f"\n[budget] {args.time_budget_min} min elapsed, stopping cleanly")
                stop = True
                budget_stop = True
                break

        # ---- correction stage: score the averaged weights on validation ---------------------
        # Runs once the stage's epochs are over (also after a resume that lands at its end, since
        # the average is persisted). The averaged model is saved as swa_<stage>.pt either way and
        # replaces best.pt ONLY if its selection score beats every epoch of the whole run.
        swa_done = out_dir / f"swa_{stage.name}.pt"
        if swa_on and swa_n >= 2 and not budget_stop and not swa_done.exists():
            last_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(swa_state)
            vm, vprob, vyy, _ = evaluate_split(model, val_ld, device, cfg.head.n_grades,
                                               args.decode, amp_enabled, amp_dtype)
            scr = screening_selection_score(vyy, vprob, cfg.screening)
            vm.update({f"screen_{k}": v for k, v in scr.items()})
            score = (scr["score"] if cfg.train.select_objective == "screening"
                     else selection_score(vm, cfg.train.select_weights, cfg.train.minority_grades))
            epoch_global += 1
            rec = {"epoch": epoch_global, "stage": f"{stage.name}_avg", "stage_epoch": 0,
                   "lambda_xai": 0.0, "train_loss": float("nan"), "epoch_sec": 0.0,
                   "selection_score": score, "averaged_epochs": swa_n,
                   **{f"val_{k}": v for k, v in vm.items()}}
            history.append(rec)
            (out_dir / "history.json").write_text(json.dumps(history, indent=2))
            save_csv_alongside(history, out_dir / "history.json")
            payload = {"model": model.state_dict(), "config": cfg.__dict__, "gla_lora": info,
                       "epoch": epoch_global, "stage": f"{stage.name}_avg", "val": vm,
                       "score": score, "ema": False, "averaged_epochs": swa_n}
            torch.save(payload, swa_done)
            print(f"[{stage.name} weight average of {swa_n} epochs] "
                  f"QWK {vm['quadratic_weighted_kappa']:.4f} F1 {vm['f1_macro']:.4f} "
                  f"| score {score:.4f} | per-grade recall "
                  f"{[round(vm[f'recall_grade_{g}'], 3) for g in range(5)]} -> {swa_done.name}")
            if np.isfinite(score) and score > best:
                best, best_epoch = score, epoch_global
                torch.save(payload, out_dir / "best.pt")
                print(f"           the weight average is the new best (score {best:.4f})")
            if np.isfinite(score) and score > stage_best:
                torch.save(payload, out_dir / f"best_{stage.name}.pt")
                print(f"           the weight average is also the best of {stage.name}")
            model.load_state_dict(last_sd)
            del last_sd

    # ---- guardrail: Objective 4's exact failure mode, made impossible to ----
    # ---- miss a second time -------------------------------------------------
    # The Objective 4 evidence pack's root cause was mechanical and silent:
    # lambda_XAI was 0 in every epoch of every run because no run ever reached
    # stage 3, and nobody checked history.json for it until an audit found it
    # after the fact. This check makes that finding automatic and immediate
    # instead of something that has to be independently rediscovered.
    max_lambda_xai = max((h.get("lambda_xai", 0.0) for h in history), default=0.0)
    if max_lambda_xai <= 0.0:
        print("\n" + "!" * 70)
        print("[WARNING] lambda_XAI was 0.0 in EVERY epoch of this run.")
        print("          The attribution-consistency loss (L_XAI) was never")
        print("          applied - this is the exact failure mode Objective 4's")
        print("          evidence pack diagnosed. Attribution will measure at")
        print("          chance (AUROC ~0.50) and this is EXPECTED, not a bug")
        print("          in scripts/21_xai_evaluation.py.")
        print(f"          This run reached stage {si + 1}/{len(cfg.train.stages)} "
              f"('{stage.name}'). XaiCfg.weight_schedule turns lambda_XAI on at "
              "stage 3 - either let the run reach it, or override with "
              "--xai-weight to apply L_XAI from stage 1.")
        print("!" * 70)
    else:
        print(f"\n[A9] lambda_XAI reached a peak of {max_lambda_xai:.4f} during "
              f"this run - the attribution-consistency loss WAS applied.")

    # ---- A10: fit the calibrator on validation logits -------------------
    print("\n[A10] fitting calibrator on the validation split")
    if not (out_dir / "best.pt").exists():
        print("[WARN] no best.pt was ever saved (selection window never filled); saving the final weights "
              "as best.pt so calibration and evaluation can proceed", flush=True)
        torch.save({"model": model.state_dict(), "config": cfg.__dict__, "gla_lora": info,
                    "epoch": epoch_global, "stage": "final", "val": {}, "score": float("nan"), "ema": False},
                   out_dir / "best.pt")
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    _, vprobs, vy, vlogits = evaluate_split(model, val_ld, device,
                                            cfg.head.n_grades, args.decode,
                                            amp_enabled, amp_dtype)
    # Calibrate the distribution the model actually predicts from: the CORAL class_probs, as
    # log-probabilities (softmax(log p / T) == p^(1/T), renormalised). The auxiliary softmax head
    # (`logits_ce`, vlogits) is NOT the head that produces the predictions, screening scores or
    # saved probabilities, so a temperature fitted on it says nothing about them. It also
    # composes with TTA, which averages class_probs.
    cal = build_calibrator(cfg.uncertainty.calibrator, cfg.head.n_grades)
    cal.fit(torch.log(torch.as_tensor(vprobs, dtype=torch.float32).clamp_min(1e-8)),
            torch.as_tensor(vy))
    torch.save({"kind": cfg.uncertainty.calibrator, "head": "class_probs",
                "state": cal.state_dict() if hasattr(cal, "state_dict") else None},
               out_dir / "calibrator.pt")
    if hasattr(cal, "temperature"):
        print(f"[A10] fitted temperature T = {cal.temperature:.4f}")

    # correction stage: its own best epoch and its weight average are evaluated as separate models,
    # so each gets its own calibrator, fitted the same way on the same validation split
    for _s in cfg.train.stages:
        if not getattr(_s, "corrections", False):
            continue
        for _name in (f"best_{_s.name}", f"swa_{_s.name}"):
            _p = out_dir / f"{_name}.pt"
            if not _p.exists():
                continue
            model.load_state_dict(torch.load(_p, map_location=device, weights_only=False)["model"])
            _, _vp, _vy, _ = evaluate_split(model, val_ld, device, cfg.head.n_grades, args.decode,
                                            amp_enabled, amp_dtype)
            _cal = build_calibrator(cfg.uncertainty.calibrator, cfg.head.n_grades)
            _cal.fit(torch.log(torch.as_tensor(_vp, dtype=torch.float32).clamp_min(1e-8)),
                     torch.as_tensor(_vy))
            torch.save({"kind": cfg.uncertainty.calibrator, "head": "class_probs",
                        "state": _cal.state_dict() if hasattr(_cal, "state_dict") else None},
                       out_dir / f"calibrator_{_name}.pt")
            print(f"[A10] {_name}: fitted temperature T = "
                  f"{getattr(_cal, 'temperature', float('nan')):.4f} -> calibrator_{_name}.pt")
    model.load_state_dict(ckpt["model"])

    np.save(out_dir / "hardness.npy", hard.hardness)
    print(f"\n[done] best selection score {best:.4f} at epoch {best_epoch} "
          f"| total {(time.time()-t_start)/60:.1f} min | artefacts in {out_dir}")


if __name__ == "__main__":
    main()

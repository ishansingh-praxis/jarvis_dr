#!/usr/bin/env python3
"""R8 built-in check at epoch 16 (user's methodology, item 10) - a watcher, the training code is untouched.

For each main seed, once outputs/r8/seed<N>/history.csv has epoch 16, on VALIDATION only:
  C1  3-epoch average of the balanced score (0.6 QWK + 0.4 macro-F1, epochs 14-16) >= 0.629 (R7's whole-run best)
  C2  grade-1 recall >= 0.25 with grade-0 recall >= 0.85 (both as epochs 14-16 averages, same window as C1)
  C3  R8 ahead of R7's curve: R8's balanced above R7's at the same epoch in at least 9 of epochs 1-16, AND the
      3-epoch average at epoch 16 above R7's 3-epoch average at epoch 16 (R7 = outputs/study/seed7, same stage plan)
All pass -> the run continues. Any fails -> the main chain and the training of that seed are stopped (SIGTERM; the
mid-epoch checkpoint stays, so the run can be resumed once the cause is found). The verdict and every number go to
outputs/r8/seed<N>/epoch16_gate.json and outputs/r8/logs/epoch16_gate.log.

    python scripts/r8_16_epoch_gate.py --seeds 101,202,303
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "r8"
LOG = OUT / "logs" / "epoch16_gate.log"
R7 = ROOT / "outputs" / "study" / "seed7" / "history.csv"
EPOCH, WIN, BAR, G1_MIN, G0_MIN, AHEAD_MIN = 16, 3, 0.629, 0.25, 0.85, 9


def say(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def curve(path: Path) -> dict[int, dict]:
    out = {}
    if not path.exists():
        return out
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            try:
                e = int(float(r["epoch"]))
                q, f1 = float(r["val_quadratic_weighted_kappa"]), float(r["val_f1_macro"])
                out[e] = {"balanced": 0.6 * q + 0.4 * f1, "qwk": q, "f1": f1,
                          "g0": float(r["val_recall_grade_0"]), "g1": float(r["val_recall_grade_1"])}
            except (KeyError, ValueError):
                continue
    return out


def avg(c: dict, key: str, end: int) -> float:
    return sum(c[e][key] for e in range(end - WIN + 1, end + 1)) / WIN


def verdict(r8: dict, r7: dict) -> dict:
    b8, b7 = avg(r8, "balanced", EPOCH), avg(r7, "balanced", EPOCH)
    g1, g0 = avg(r8, "g1", EPOCH), avg(r8, "g0", EPOCH)
    ahead = sum(r8[e]["balanced"] > r7[e]["balanced"] for e in range(1, EPOCH + 1) if e in r7)
    c = {"C1_avg3_balanced_ge_0.629": {"value": round(b8, 4), "pass": b8 >= BAR},
         "C2_g1_ge_0.25_with_g0_ge_0.85": {"g1_avg3": round(g1, 4), "g0_avg3": round(g0, 4),
                                            "pass": g1 >= G1_MIN and g0 >= G0_MIN},
         "C3_ahead_of_R7": {"epochs_ahead_of_16": int(ahead), "r8_avg3": round(b8, 4), "r7_avg3": round(b7, 4),
                            "pass": ahead >= AHEAD_MIN and b8 > b7}}
    return {"epoch": EPOCH, "window": f"epochs {EPOCH - WIN + 1}-{EPOCH}", "checks": c,
            "passed": all(v["pass"] for v in c.values()),
            "per_epoch": {e: {"r8": round(r8[e]["balanced"], 4), "r7": round(r7[e]["balanced"], 4) if e in r7 else None}
                          for e in range(1, EPOCH + 1)}}


def pids(pattern: str) -> list[int]:
    r = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split() if int(x) != os.getpid()]


def stop_seed(seed: int) -> None:
    # chain first (so no later seed or post-training step starts), then the orchestrator, then the training
    for pat in ("outputs/r8/logs/main_chain.sh", "outputs/r8/logs/main_seeds.sh", "r8/run_r8.py",
                f"r8/scripts/03_train.py.*--tag seed{seed}"):
        for p in pids(pat):
            try:
                os.kill(p, signal.SIGTERM)
                say(f"seed {seed}: sent SIGTERM to pid {p} ({pat})")
            except ProcessLookupError:
                pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="101,202,303")
    ap.add_argument("--poll", type=int, default=120)
    ap.add_argument("--dry", action="store_true", help="evaluate and report, never stop anything")
    a = ap.parse_args()
    r7 = curve(R7)
    if len(r7) < EPOCH:
        raise SystemExit(f"R7 reference curve incomplete: {R7}")
    for seed in [int(s) for s in a.seeds.split(",")]:
        out = OUT / f"seed{seed}" / "epoch16_gate.json"
        if out.exists():
            say(f"seed {seed}: already checked ({'PASS' if json.loads(out.read_text())['passed'] else 'FAIL'})")
            continue
        say(f"seed {seed}: waiting for epoch {EPOCH}")
        while True:
            r8 = curve(OUT / f"seed{seed}" / "history.csv")
            if all(e in r8 for e in range(1, EPOCH + 1)):
                break
            time.sleep(a.poll)
        v = verdict(r8, r7)
        v["seed"] = seed
        v["checked_utc"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
        out.write_text(json.dumps(v, indent=1))
        say(f"seed {seed}: epoch-{EPOCH} check {'PASS' if v['passed'] else 'FAIL'} " +
            "; ".join(f"{k}={'ok' if x['pass'] else 'FAIL'}" for k, x in v["checks"].items()) + f" -> {out}")
        if not v["passed"]:
            if a.dry:
                say(f"seed {seed}: --dry, nothing stopped")
            else:
                stop_seed(seed)
                say(f"seed {seed}: STOPPED at the epoch-{EPOCH} check - find the cause before resuming "
                    f"(checkpoint kept: outputs/r8/seed{seed}/checkpoint.pt)")
            return


if __name__ == "__main__":
    main()

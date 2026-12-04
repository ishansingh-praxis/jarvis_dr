#!/usr/bin/env python3
"""R9 orchestrator (plan approved 4 Dec 2026). Idempotent: a step whose output exists is skipped, so re-running
this file after a crash/reboot continues where it stopped (training itself resumes from checkpoint.pt).

    nohup python r9/run_r9.py > outputs/r9/logs/run_r9.nohup.log 2>&1 &
    python r9/run_r9.py --list            # step table
    python r9/run_r9.py --only t1_smoke_train,t2_smoke_eval

Steps: wait for the R8 chain -> teacher targets -> R8 held-out decode -> end-to-end smoke test (train all 5 stages
on a tiny subset incl. 640 px S4, weight averaging, gate rollback; then 6-view TTA eval + decode-ready preds) ->
fresh 48-epoch R9 run -> 6-view TTA eval of 3 snapshots on 5 cohorts -> snapshot ensemble -> decoding ->
XAI -> R9 vs R8 comparison -> report.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "r9" / "scripts"
C = ROOT / "data" / "cache_r8"
OUT = ROOT / "outputs" / "r9"
RUN = OUT / "run"
R8S = ROOT / "outputs" / "r8" / "seed101"
LOG = OUT / "logs"
PY = sys.executable
TTA6 = "orig,hflip,rot10,rotm10,scale09,scale11"
COHORTS = (("val", "eyepacs", "val", "", "predictions_val_tta.npz"),
           ("test", "eyepacs", "test", "", "predictions_test_tta.npz"),
           ("messidor2", "messidor2", "test", "messidor2", "predictions_test_tta_messidor2.npz"),
           ("idrid", "idrid", "test", "idrid", "predictions_test_tta_idrid.npz"),
           ("fdr26", "fdr26", "test", "external", "predictions_test_tta_external.npz"))
SNAPS = (("best", "best.pt"), ("s4best", "best_s4_full.pt"), ("s4swa", "swa_s4_full.pt"))
CPU_ENV = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}

COMMON = ["--batch-size", "16", "--grad-accum", "1", "--global-size", "512", "--crop-size", "320", "--crop-input", "320",
          "--n-crops", "8", "--device", "auto", "--workers", "20",
          "--retfound-ckpt", str(ROOT / "data/checkpoints/RETFound_MAE/pytorch_model.bin"), "--amp", "--grad-checkpoint",
          "--sampling-power", "-0.25", "--class-weight-power", "0", "--select-weights", "qwk=0.6,macro_f1=0.4",
          "--drop-path", "0.2", "--layer-decay", "0.65", "--backbone-lr", "2e-5", "--xai-loss", "mass",
          "--loss-queue", "4096", "--colour-ref", str(ROOT / "outputs/r8/audit/colour_reference.json"),
          "--label-smoothing", "0.1", "--under-main", "0.15", "--under-stages", "3,4", "--robust-from-stage", "0",
          "--lesion-channels", "4", "--r8-preproc", "raw", "--no-alpp",
          "--noise-weights", str(ROOT / "outputs/r8/label_noise/noise_weights_r8.csv"),
          "--loss-w", "contrastive=0.0,pa=0,lesion=0.3", "--xai-weight", "0,0,0.02,0.02,0",
          "--lesion-thresholds", "0.15,0.8,0.8,0.45"]
R9F = ["--r9", "--r9-lesfeat-dir", str(ROOT / "outputs/r8/baselines"),
       "--r9-teacher", str(OUT / "teacher" / "teacher_train.npz"),
       "--r9-kd-weight", "0.3,0.3,0.3,0.3,0", "--r9-gate-ref", str(R8S / "history.csv"),
       "--r9-s4-global", "640", "--r9-s4-from-best", "--r9-swa-stage", "s4_full", "--r9-s5-guard", "0.85",
       "--stage-override", "s4_full:backbone_lr=2e-5,layer_decay=0.75",
       "--stage-override", "s5_crt:sampling_power=-0.5"]


def ist() -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%d %b %I:%M %p IST")


def train_cmd(tag: str, smoke: bool) -> list[str]:
    budget = (["--stage-epochs", "1,1,1,1,1", "--samples-per-epoch", "64", "--max-train", "200", "--max-val", "96",
               "--patience", "99", "--select-smooth", "1", "--r9-max-retries", "1", "--r9-max-retries-run", "2"]
              if smoke else
              ["--stage-epochs", "5,12,14,14,3", "--samples-per-epoch", "8000", "--patience", "14", "--select-smooth", "3",
               "--r9-max-retries", "3", "--r9-max-retries-run", "12"])
    return [PY, str(S / "03_train.py"), "--cache", str(C / "eyepacs"), "--out", str(OUT if smoke else OUT),
            "--tag", tag, "--seed", "101", *COMMON, *budget, *R9F]


def steps() -> list[dict]:
    st: list[dict] = []

    def add(id_, gpu, cmd, done, desc, retries=0):
        st.append({"id": id_, "gpu": gpu, "cmd": cmd, "done": done, "desc": desc, "retries": retries})

    add("t0_teacher", True, [PY, str(S / "r9_01_teacher.py"), "--ckpt", str(R8S / "best.pt"), "--cache", str(C / "eyepacs"),
                             "--out", str(OUT / "teacher" / "teacher_train.npz")],
        lambda: (OUT / "teacher" / "teacher_train.npz").exists(), "R8 teacher probabilities on the TRAIN split", 2)
    add("t0_r8_heldout_decode", False, [PY, str(S / "r8_09_decode.py"), "--pred-dir", str(R8S), "--out", str(OUT / "r8_decode_heldout")],
        lambda: (OUT / "r8_decode_heldout" / "decoded_results.json").exists(), "R8 re-decoded with the held-out val estimate")
    sm = OUT / "smoke"
    add("t1_smoke_train", True, train_cmd("smoke", True),
        lambda: (sm / "best.pt").exists() and (sm / "history.csv").exists(), "smoke: all 5 stages on a tiny subset")
    add("t2_smoke_eval", True, [PY, str(S / "04_evaluate.py"), "--ckpt", str(sm / "best.pt"), "--cache", str(C / "idrid"),
                                "--split", "test", "--predictions-only", "--tta", "--tta-views", TTA6, "--pred-tag", "idrid",
                                "--out", str(sm / "evaluation_idrid.json"), "--device", "auto"],
        lambda: (sm / "evaluation_idrid.json").exists(), "smoke: 6-view TTA eval of the smoke checkpoint")
    add("p1_train", True, train_cmd("run", False),
        lambda: (RUN / "best.pt").exists() and _train_finished(), "R9 fresh 48-epoch run (must beat R8 every epoch)", 3)
    for sn, fn in SNAPS:
        rd = RUN / f"snap_{sn}"
        for name, cache, split, tg, pf in COHORTS:
            add(f"p2_eval_{sn}_{name}", True,
                lambda rd=rd, fn=fn, cache=cache, split=split, tg=tg, name=name: _eval(rd, fn, cache, split, tg, name),
                lambda rd=rd, pf=pf, fn=fn: (rd / pf).exists() or not (RUN / fn).exists(), f"6-view TTA {sn}: {name}", 1)
    add("p3_decode_best", False, [PY, str(S / "r8_09_decode.py"), "--pred-dir", str(RUN / "snap_best"), "--out", str(RUN / "snap_best" / "decode")],
        lambda: (RUN / "snap_best" / "decode" / "decoded_results.json").exists(), "decode R9 best.pt")
    add("p3_ensemble", False, lambda: [PY, str(S / "r8_15_ensemble.py"), "--seed-dirs",
                                       *[str(RUN / f"snap_{sn}") for sn, fn in SNAPS if (RUN / fn).exists()],
                                       "--out", str(OUT / "ensemble")],
        lambda: (OUT / "ensemble" / "predictions_val_tta.npz").exists(), "snapshot ensemble (best + S4 best + S4 average)")
    add("p3_decode_ensemble", False, [PY, str(S / "r8_09_decode.py"), "--pred-dir", str(OUT / "ensemble"), "--out", str(OUT / "ensemble" / "decode")],
        lambda: (OUT / "ensemble" / "decode" / "decoded_results.json").exists(), "decode the ensemble")
    add("p4_xai", True, [PY, str(S / "r8_12_xai_eval.py"), "--ckpt", str(RUN / "best.pt"), "--caches",
                         str(C / "xai_idrid_seg"), str(C / "xai_ddr_test"), "--out", str(RUN / "xai")],
        lambda: (RUN / "xai" / "xai_eval.json").exists(), "XAI vs IDRiD + DDR-test expert masks", 1)
    add("p5_compare", False, [PY, str(S / "r8_13_final_comparison.py"), "--ref", f"R9_ensemble={OUT / 'ensemble' / 'decode'}",
                              "--cmp", f"R9_best={RUN / 'snap_best' / 'decode'}", f"R8_seed101={R8S / 'decode'}",
                              "--xai", str(RUN / "xai" / "xai_eval.json"), "--out", str(OUT / "final_comparison")],
        lambda: (OUT / "final_comparison" / "final_comparison.json").exists(), "R9 vs R8: paired patient bootstrap / DeLong / Holm")
    add("p6_report", False, [PY, str(S / "r9_02_report.py")], lambda: False, "R9 report PDF")
    return st


def _train_finished() -> bool:
    import json
    h = RUN / "history.json"
    if not h.exists():
        return False
    hist = json.loads(h.read_text())
    return any(r.get("stage") == "s5_crt" and r.get("stage_epoch") == 3 for r in hist)


def _eval(rd: Path, fn: str, cache, split, tg, name) -> list[str]:
    rd.mkdir(parents=True, exist_ok=True)
    link = rd / "best.pt"
    if not link.exists():
        link.symlink_to(RUN / fn)
    return [PY, str(S / "04_evaluate.py"), "--ckpt", str(link), "--cache", str(C / cache), "--split", split,
            "--predictions-only", "--tta", "--tta-views", TTA6, *(["--pred-tag", tg] if tg else []),
            "--out", str(rd / f"evaluation_{name}.json"), "--device", "auto"]


def wait_r8_chain():
    while subprocess.run(["pgrep", "-f", "seed101_report_chain_v2.sh"], capture_output=True).returncode == 0:
        print(f"[{ist()}] waiting for the R8 chain (seed101_report_chain_v2) to finish", flush=True)
        time.sleep(300)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args()
    LOG.mkdir(parents=True, exist_ok=True)
    st = steps()
    if a.list:
        for s in st:
            print(f"{s['id']:<28} {'GPU' if s['gpu'] else 'CPU'}  {'done' if s['done']() else '    '}  {s['desc']}")
        return
    only = {x for x in a.only.split(",") if x}
    if not a.no_wait:
        wait_r8_chain()
    ledger = OUT / "steps.csv"
    for s in st:
        if only and s["id"] not in only:
            continue
        if s["done"]():
            print(f"[{ist()}] {s['id']}: already done - skipped", flush=True)
            continue
        for attempt in range(s["retries"] + 1):
            cmd = s["cmd"]() if callable(s["cmd"]) else s["cmd"]
            env = {**os.environ, **({} if s["gpu"] else CPU_ENV), "PYTHONUNBUFFERED": "1"}
            t0 = time.time()
            print(f"[{ist()}] {s['id']}: start (attempt {attempt + 1}) - {s['desc']}", flush=True)
            with open(LOG / f"{s['id']}.log", "a") as lf:
                lf.write(f"===== {ist()} {' '.join(cmd)}\n"); lf.flush()
                rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT)).returncode
            mins = (time.time() - t0) / 60
            ok = rc == 0 and (s["done"]() or s["id"] == "p6_report")
            new = not ledger.exists()
            with open(ledger, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["time_ist", "step", "attempt", "rc", "ok", "minutes"])
                w.writerow([ist(), s["id"], attempt + 1, rc, ok, round(mins, 1)])
            print(f"[{ist()}] {s['id']}: {'ok' if ok else f'FAILED rc={rc}'} ({mins:.1f} min)", flush=True)
            if ok:
                break
            time.sleep(30)
        else:
            print(f"[{ist()}] {s['id']}: FAILED after {s['retries'] + 1} attempts - stopping; see {LOG / (s['id'] + '.log')}",
                  flush=True)
            sys.exit(1)
        if s["id"] == "t2_smoke_eval":
            print(f"[{ist()}] smoke test passed - the fresh R9 run starts now", flush=True)
    print(f"[{ist()}] R9 pipeline complete", flush=True)


if __name__ == "__main__":
    main()

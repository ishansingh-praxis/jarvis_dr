#!/usr/bin/env python3
"""R8 end-to-end pipeline (docs/R8_methodology_plan.md). Resumable: re-run the same command.

Every step writes a log to outputs/r8/logs/<step>.log and a row to outputs/r8/steps.csv; a step
whose `done` check passes is skipped. GPU steps wait until the EXISTING study pipeline (seed
2024 resume, run_all, design A) has fully finished, so R8 never competes with it. Nothing from
seeds 1337/2024/7 is read by any step before the final comparison.

    nohup python r8/run_r8.py > outputs/r8/logs/run_r8.nohup.log 2>&1 &
    python r8/run_r8.py --only p6_screen        # one step
    python r8/run_r8.py --until p7_train_seed101
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R8 = ROOT / "r8"
S = R8 / "scripts"
OUT = ROOT / "outputs" / "r8"
LOG = OUT / "logs"
C = ROOT / "data" / "cache_r8"
PY = sys.executable
RETFOUND = ROOT / "data" / "checkpoints" / "RETFound_MAE" / "pytorch_model.bin"
COHORTS = ("eyepacs", "messidor2", "idrid", "fdr26")
SCREEN_MODES = ("raw", "rmln_g", "rmln_lc")   # RMLN-G = retina-masked Graham, RMLN-LC = retina-masked local mean-std (tests A3-A6)

# training settings shared by the screen and the full runs (each one justified in the plan, Part B)
COMMON = ["--batch-size", "16", "--grad-accum", "1", "--global-size", "512", "--crop-size", "320",
          "--crop-input", "320", "--n-crops", "8", "--device", "auto", "--workers", "20",
          "--retfound-ckpt", str(RETFOUND), "--amp", "--grad-checkpoint",
          "--sampling-power", "-0.25", "--class-weight-power", "0", "--select-weights", "qwk=0.6,macro_f1=0.4",
          "--drop-path", "0.2", "--layer-decay", "0.65", "--backbone-lr", "2e-5", "--xai-loss", "mass",
          "--loss-queue", "4096", "--colour-ref", str(OUT / "audit" / "colour_reference.json"),
          "--label-smoothing", "0.1", "--under-main", "0.15", "--under-stages", "3,4",
          "--robust-from-stage", "2", "--lesion-channels", "4"]


def old_pipeline_busy() -> bool:
    """True while any process of the existing study pipeline is alive (not R8's own)."""
    pats = ["seeds_finish_epochs.sh", "run_all.py", "comparison_parallel.sh", f"{ROOT}/scripts/"]
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout.splitlines()
    return any(any(p in line for p in pats) and "/r8/" not in line for line in out)


# GPU memory (GB) each kind of step needs; a step starts once free memory >= need + HEADROOM, so the
# existing study pipeline (sharing the GPU) always keeps a safety margin for its own next step
GPU_NEED = {"p13_": 50, "p4_seg": 10, "p5_": 12, "p6_seg_predict": 10, "p6_pilot_eval": 25, "p6_pilot_xai": 30, "p6_screen": 50, "p6_sens": 50, "p6_pilot": 50, "p7_train": 50,
            "p9_eval": 25, "p10_xai": 30, "p11_": 40}
HEADROOM = 20


def gpu_free_gb() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split()
    return float(out[0]) / 1024 if out else 0.0


def need_gb(sid: str) -> float:
    return next((v for k, v in GPU_NEED.items() if sid.startswith(k)), 20)


def r8_cache_builds_running() -> bool:
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout.splitlines()
    return any("r8_02_build_cache.py" in l and "python" in l for l in out)


def say(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {msg}"
    print(line, flush=True)
    with (LOG / "run_r8.log").open("a") as fh:
        fh.write(line + "\n")


def gate_passed() -> bool:
    f = OUT / "lesion" / "segmenter_test.json"
    return f.exists() and json.loads(f.read_text()).get("gate_passed", False)


def lesion_flags(weight: float = 0.3, on: bool = True, contrastive: float = 0.1,
                 xai_weight: str = "0,0,0.02,0.05,0") -> list[str]:
    """Real lesion maps only if the segmenter met its DDR-test targets; otherwise (or on=False) lesion/XAI off."""
    if gate_passed() and on:
        thr = json.loads((OUT / "lesion" / "segmenter_test.json").read_text())["classes"]
        t = ",".join(str(thr[k]["threshold"]) for k in ("MA", "HE", "EX", "SE"))
        return ["--loss-w", f"contrastive={contrastive},pa=0,lesion={weight}", "--xai-weight", xai_weight,
                "--lesion-thresholds", t]
    return ["--loss-w", f"contrastive={contrastive},pa=0,lesion=0", "--xai-weight", "0"]


def final_settings() -> dict:
    """Settings decided by the sensitivity study (r8_08_decide.py) or, since 3 Dec 2026, by the diagnosis tests
    (r8_17_test_decide.py); defaults until then. robust_from_stage / contrastive_weight / crop_size default to the
    values in COMMON / lesion_flags, so a settings file without them reproduces the original R8 recipe exactly."""
    f = OUT / "sens" / "final_settings.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    return {"r8_preproc": d.get("r8_preproc", None), "no_alpp": d.get("no_alpp", False),
            "lesion_weight": d.get("lesion_weight", 0.3), "lesion_on": d.get("lesion_on", True),
            "robust_from_stage": int(d.get("robust_from_stage", 2)),
            "contrastive_weight": float(d.get("contrastive_weight", 0.1)),
            "crop_size": int(d.get("crop_size", 320)),
            "xai_weight": str(d.get("xai_weight", "0,0,0.02,0.05,0")),
            "stage_overrides": list(d.get("stage_overrides", []))}


def recipe_overrides(f: dict) -> list[str]:
    """Flags that override COMMON (argparse keeps the last value): robustness augmentation and crop window."""
    return ["--robust-from-stage", str(f["robust_from_stage"]), "--crop-size", str(f["crop_size"]),
            *[x for so in f.get("stage_overrides", []) for x in ("--stage-override", so)]]


def final_flags() -> list[str]:
    f = final_settings()
    return ["--r8-preproc", f["r8_preproc"] or chosen_preproc(), *(["--no-alpp"] if f["no_alpp"] else []),
            "--noise-weights", str(OUT / "label_noise" / "noise_weights_r8.csv"),
            *lesion_flags(f["lesion_weight"], f["lesion_on"], f["contrastive_weight"], f["xai_weight"]),
            *recipe_overrides(f)]


def chosen_preproc() -> str:
    f = OUT / "screen" / "choice.json"
    return json.loads(f.read_text())["r8_preproc"]


def train_cmd(tag: str, seed: int, mode: str, screen: bool, extra=None, out=None) -> list[str]:
    # NB --stage-epochs must list one value per stage kept: 03_train zips it with the stage plan, so a
    # shorter list DROPS the remaining stages (screen: stages 1-3 only; full: all five incl. s5_crt)
    budget = (["--stage-epochs", "2,3,3", "--samples-per-epoch", "6000", "--patience", "99"]
              if screen else
              ["--stage-epochs", "5,12,14,14,3", "--samples-per-epoch", "8000",
               "--patience", "14", "--select-smooth", "3"])
    flags = (extra if extra is not None else
             ["--r8-preproc", mode, "--noise-weights", str(OUT / "label_noise" / "noise_weights_r8.csv"), *lesion_flags()])
    if not screen and extra is None:
        flags = final_flags()
    return [PY, str(S / "03_train.py"), "--cache", str(C / "eyepacs"),
            "--out", str(out or (OUT if not screen else OUT / "screen")),
            "--tag", tag, "--seed", str(seed), *COMMON, *budget, *flags]


def sens_cmd(tag: str, seed: int = 101, no_alpp=False, lesion_weight=0.3, lesion_on=True) -> list[str]:
    """One-factor sensitivity run: identical to the screen run of the chosen preprocessing except the factor."""
    extra = ["--r8-preproc", chosen_preproc(), *(["--no-alpp"] if no_alpp else []),
             "--noise-weights", str(OUT / "label_noise" / "noise_weights_r8.csv"), *lesion_flags(lesion_weight, lesion_on)]
    return train_cmd(tag, seed, chosen_preproc(), screen=True, extra=extra, out=OUT / "sens")


def pilot_cmd() -> list[str]:
    """Pilot: R8's real settings (8,000 images/epoch, 3-epoch selection window), stages 1-4 at 2,5,6,3 epochs.
    Go/no-go (validation only): reach R7's final best (0.629) within 16 epochs, G1 >= 0.25 with G0 >= 0.85."""
    return [PY, str(S / "03_train.py"), "--cache", str(C / "eyepacs"), "--out", str(OUT / "pilot"), "--tag", "pilot",
            "--seed", "101", *COMMON, "--stage-epochs", "2,5,6,3", "--samples-per-epoch", "8000", "--patience", "99",
            "--select-smooth", "3", *final_flags()]


def steps(seed_list):
    st = []
    front = []
    add = lambda sid, gpu, cmd, done, why: st.append(dict(id=sid, gpu=gpu, cmd=cmd, done=done, why=why))
    for c in COHORTS:
        add(f"p2_cache_{c}", False,
            [PY, str(S / "r8_02_build_cache.py"), "--cohort", c, "--out", str(C / c), "--workers", "8",
             *([] if c == "eyepacs" else ["--quality-reference", str(C / "eyepacs" / "quality_reference.json")])],
            lambda c=c: (C / c / "meta.csv").exists(), "compressed raw-field cache")
    add("p1_p3_audit_colour", False, [PY, str(S / "r8_01_audit.py"), "--cache", str(C / "eyepacs"), "--out", str(OUT / "audit")],
        lambda: (OUT / "audit" / "colour_reference.json").exists(), "data audit + colour reference")
    add("p4_seg_prepare", False, [PY, str(S / "r8_04_lesion_segmenter.py"), "prepare"],
        lambda: (OUT / "lesion" / "ddr_test_y.npy").exists(), "DDR fields + masks")
    add("p4_seg_train", True, [PY, str(S / "r8_04_lesion_segmenter.py"), "train"],
        lambda: (OUT / "lesion" / "train_history.json").exists() and
        len(json.loads((OUT / "lesion" / "train_history.json").read_text())) >= 60, "lesion segmenter")
    add("p4_seg_test", True, [PY, str(S / "r8_04_lesion_segmenter.py"), "test"],
        lambda: (OUT / "lesion" / "segmenter_test.json").exists(), "DDR-test quality check")
    for c in COHORTS:
        add(f"p4_seg_predict_{c}", True, [PY, str(S / "r8_04_lesion_segmenter.py"), "predict", "--cache", str(C / c)],
            lambda c=c: (C / c / "crops.npy").exists(), "lesion maps + crop centres")
    add("p5_label_noise", True, [PY, str(S / "r8_05_label_noise.py"), "--cache", str(C / "eyepacs"),
                                 "--out", str(OUT / "label_noise")],
        lambda: (OUT / "label_noise" / "noise_weights_r8.csv").exists(), "out-of-fold label-noise weights")
    for m in SCREEN_MODES:
        add(f"p6_screen_{m}", True, lambda m=m: train_cmd(f"screen_{m}", 101, m, screen=True),
            lambda m=m: (OUT / "screen" / f"screen_{m}" / "history.json").exists() and
            len(json.loads((OUT / "screen" / f"screen_{m}" / "history.json").read_text())) >= 8,
            "preprocessing screen (short fine-tune)")
    add("p6_choose", False, [PY, str(S / "r8_06_choose_preproc.py"), "--screen", str(OUT / "screen")],
        lambda: (OUT / "screen" / "choice.json").exists(), "choose preprocessing on validation")
    SENS = {"s0_seed202": dict(seed=202), "s2_no_alpp": dict(no_alpp=True),
            "s3_lesion0.1": dict(lesion_weight=0.1), "s7_no_lesion": dict(lesion_on=False)}
    for k, kw in SENS.items():
        add(f"p6_sens_{k}", True, lambda k=k, kw=kw: sens_cmd(k, **kw),
            lambda k=k: (OUT / "sens" / k / "history.json").exists() and
            len(json.loads((OUT / "sens" / k / "history.json").read_text())) >= 8, "sensitivity run (one factor)")
    add("p6_decide", False, [PY, str(S / "r8_08_decide.py")],
        lambda: (OUT / "sens" / "final_settings.json").exists(), "decide final settings vs the noise floor")
    add("p6_pilot", True, lambda: pilot_cmd(),
        lambda: (OUT / "pilot" / "pilot" / "history.json").exists() and
        len(json.loads((OUT / "pilot" / "pilot" / "history.json").read_text())) >= 16,
        "16-epoch pilot of the chosen preprocessing (go/no-go evidence vs R7's curve)")
    add("p6_pilot_report", False, [PY, str(S / "r8_07_pilot_report.py")],
        lambda: (OUT / "pilot" / "pilot_report.json").exists(), "pilot go/no-go report (validation only)")
    # ---- chain test on the pilot model (validation + expert-mask sets only; test/externals stay untouched) ----
    PB = OUT / "pilot" / "pilot"
    TTA6 = "orig,hflip,rot10,rotm10,scale09,scale11"
    add("p6_pilot_eval_val", True, [PY, str(S / "04_evaluate.py"), "--ckpt", str(PB / "best.pt"), "--cache", str(C / "eyepacs"),
                                    "--split", "val", "--predictions-only", "--tta", "--tta-views", TTA6,
                                    "--out", str(PB / "evaluation_val.json"), "--device", "auto"],
        lambda: (PB / "predictions_val_tta.npz").exists(), "pilot: 6-view TTA predictions on validation")
    add("p6_pilot_decode", False, [PY, str(S / "r8_09_decode.py"), "--pred-dir", str(PB), "--out", str(OUT / "pilot" / "decode")],
        lambda: (OUT / "pilot" / "decode" / "decoded_results.json").exists(), "pilot: calibration/decoding/referral (P8)")
    for c in ("xai_idrid_seg", "xai_ddr_test"):
        add(f"p6_seg_predict_{c}", True, [PY, str(S / "r8_04_lesion_segmenter.py"), "predict", "--cache", str(C / c)],
            lambda c=c: (C / c / "crops.npy").exists(), "lesion maps for the XAI expert-mask sets")
    add("p6_pilot_xai", True, [PY, str(S / "r8_12_xai_eval.py"), "--ckpt", str(PB / "best.pt"), "--caches",
                               str(C / "xai_idrid_seg"), str(C / "xai_ddr_test"), "--out", str(OUT / "pilot" / "xai")],
        lambda: (OUT / "pilot" / "xai" / "xai_eval.json").exists(), "pilot: XAI vs expert masks (P10)")
    # ---- P13 proof of contribution (only with --p13; full-length, seed 101, same protocol as the main run) ----
    def p13(tag, flags_fn):
        return lambda: train_cmd(tag, 101, "x", screen=False, extra=flags_fn(), out=OUT / "p13")
    def ff(**over):
        f = {**final_settings(), **over}
        return ["--r8-preproc", f["r8_preproc"] or chosen_preproc(), *(["--no-alpp"] if f["no_alpp"] else []),
                "--noise-weights", str(OUT / "label_noise" / "noise_weights_r8.csv"),
                *lesion_flags(f["lesion_weight"], f["lesion_on"], f["contrastive_weight"]), *recipe_overrides(f),
                *f.get("extra", [])]
    P13 = {"p13_baseline_plain_retfound": lambda: ff(lesion_on=False, extra=["--ablate", "moe,fusion,local,crop_moe,lesion_gate"]),
           "p13_abl_graham_original": lambda: ff(r8_preproc="graham_original"),
           "p13_abl_no_lesion_maps": lambda: ff(lesion_on=False),
           "p13_abl_alpp_flipped": lambda: ff(no_alpp=not final_settings()["no_alpp"])}
    # ---- main study (user decision 3 Dec 2026): per seed train -> 6-view TTA on val / test / Messidor-2 / IDRiD /
    # FDR26 -> validation-fitted decoding (P8) -> XAI vs expert masks (P10); then ensemble, decode, final comparison
    def post(tag, rd, xai=True):
        ck = str(rd / "best.pt")
        ev = lambda cache, split, tag_, name: [PY, str(S / "04_evaluate.py"), "--ckpt", ck, "--cache", str(C / cache),
                                               "--split", split, "--predictions-only", "--tta", "--tta-views", TTA6,
                                               *(["--pred-tag", tag_] if tag_ else []),
                                               "--out", str(rd / f"evaluation_{name}.json"), "--device", "auto"]
        for name, cache, split, tg, fn in (("val", "eyepacs", "val", "", "predictions_val_tta.npz"),
                                           ("test", "eyepacs", "test", "", "predictions_test_tta.npz"),
                                           ("messidor2", "messidor2", "test", "messidor2", "predictions_test_tta_messidor2.npz"),
                                           ("idrid", "idrid", "test", "idrid", "predictions_test_tta_idrid.npz"),
                                           ("fdr26", "fdr26", "test", "external", "predictions_test_tta_external.npz")):
            add(f"p9_eval_{name}_{tag}", True, ev(cache, split, tg, name), lambda f=rd / fn: f.exists(),
                f"6-view TTA predictions: {name}")
        add(f"p8_decode_{tag}", False, [PY, str(S / "r8_09_decode.py"), "--pred-dir", str(rd), "--out", str(rd / "decode")],
            lambda: (rd / "decode" / "decoded_results.json").exists(), "calibration / decoding / referral, fitted on val")
        if xai:
            add(f"p10_xai_{tag}", True, [PY, str(S / "r8_12_xai_eval.py"), "--ckpt", ck, "--caches",
                                         str(C / "xai_idrid_seg"), str(C / "xai_ddr_test"), "--out", str(rd / "xai")],
                lambda: (rd / "xai" / "xai_eval.json").exists(), "XAI vs IDRiD + DDR-test expert masks")

    for sd in seed_list:
        add(f"p7_train_seed{sd}", True, lambda sd=sd: train_cmd(f"seed{sd}", sd, chosen_preproc(), screen=False),
            lambda sd=sd: (OUT / f"seed{sd}" / "history.json").exists() and
            any(h.get("stage") == "s5_crt" and h.get("stage_epoch") == 3
                for h in json.loads((OUT / f"seed{sd}" / "history.json").read_text())), "main training")
        post(f"seed{sd}", OUT / f"seed{sd}")
        if sd == seed_list[0]:
            # user decision 3 Dec 2026: re-run the 18 fixed study baselines (scripts/07_compare_models.py) on the GPU
            # right after the first seed, before the next seed trains. Never blocks R8: the marker is written even
            # if the rerun fails (the outcome is in its log and in outputs/study/comparison_v2).
            mk = ROOT / "outputs" / "study" / "comparison_v2" / "ATTEMPTED"
            add("p11_baselines_v2", True,
                ["bash", "-c", f"bash {ROOT}/outputs/study/tools/rerun_baselines_v2.sh; echo rc=$? > {mk}"],
                lambda mk=mk: mk.exists(), "fixed study baselines rerun (comparison_v2)")
    seed_dirs = [OUT / f"seed{sd}" for sd in seed_list]
    add("p12_ensemble", False, [PY, str(S / "r8_15_ensemble.py"), "--seed-dirs", *map(str, seed_dirs), "--out", str(OUT / "ensemble")],
        lambda: (OUT / "ensemble" / "predictions_test_tta_external.npz").exists(), f"{len(seed_list)}-seed ensemble")
    add("p12_decode_ensemble", False, [PY, str(S / "r8_09_decode.py"), "--pred-dir", str(OUT / "ensemble"), "--out", str(OUT / "ensemble" / "decode")],
        lambda: (OUT / "ensemble" / "decode" / "decoded_results.json").exists(), "decode the ensemble")
    OLD = ROOT / "outputs" / "study"
    for o in ("7", "2024", "1337"):
        add(f"p14_decode_old_seed{o}", False, [PY, str(S / "r8_09_decode.py"), "--pred-dir", str(OLD / f"seed{o}"),
                                               "--out", str(OUT / "old_seeds_decode" / f"seed{o}")],
            lambda o=o: (OUT / "old_seeds_decode" / f"seed{o}" / "decoded_results.json").exists(), "decode old seed identically")

    def final_cmp(out, extra):
        cmps = [f"R8_seed{sd}={OUT / f'seed{sd}' / 'decode'}" for sd in seed_list] + \
               [f"{n}={OUT / 'old_seeds_decode' / f'seed{o}' }" for n, o in (("R7_seed7", "7"), ("seed2024", "2024"), ("seed1337", "1337"))] + extra
        return [PY, str(S / "r8_13_final_comparison.py"), "--ref", f"R8_ensemble={OUT / 'ensemble' / 'decode'}", "--cmp", *cmps,
                "--xai", str(OUT / f"seed{seed_list[0]}" / "xai" / "xai_eval.json"), "--out", str(out)]
    add("p14_final_comparison", False, final_cmp(OUT / "final_comparison", []),
        lambda: (OUT / "final_comparison" / "final_comparison.json").exists(), "final comparison (R8 vs seeds 7/2024/1337)")
    # ---- P13 proof of contribution: after the main seeds, then the comparison is re-run with them
    for k, fn in P13.items():
        add(k, True, p13(k, fn), lambda k=k: (OUT / "p13" / k / "history.json").exists() and
            any(h.get("stage") == "s5_crt" and h.get("stage_epoch") == 3
                for h in json.loads((OUT / "p13" / k / "history.json").read_text())), "P13 baseline / ablation (full length)")
        post(k, OUT / "p13" / k, xai=False)
    add("p13_final_comparison", False,
        final_cmp(OUT / "final_comparison_p13", [f"{k}={OUT / 'p13' / k / 'decode'}" for k in P13]),
        lambda: (OUT / "final_comparison_p13" / "final_comparison.json").exists(), "final comparison incl. P13")
    seg_first = [x for x in st if x["id"] in ("p4_seg_prepare", "p4_seg_train", "p4_seg_test")]
    return seg_first + [x for x in st if x not in seg_first]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="101")
    ap.add_argument("--only", default=None)
    ap.add_argument("--until", default=None)
    ap.add_argument("--confirm-main", action="store_true",
                    help="run the main R8 training (P7). Without it the pipeline stops after the pilot.")
    ap.add_argument("--p13", action="store_true", help="run the P13 baseline + ablations (user decision after the pilot)")
    ap.add_argument("--no-wait", action="store_true", help="do not wait for the old pipeline (testing only)")
    ap.add_argument("--main", action="store_true",
                    help="main study only (user decision 3 Dec 2026): skip screen / sensitivity / pilot steps and run "
                         "training + evaluation + decoding + XAI per seed, ensemble and final comparison")
    a = ap.parse_args()
    LOG.mkdir(parents=True, exist_ok=True)
    plan = steps([int(x) for x in a.seeds.split(",")])
    # the P2 cache builds may already be running from outputs/r8/logs/p2_caches.sh: never start a second copy
    NO_CACHE_NEEDED = ("p4_seg_prepare", "p4_seg_train", "p4_seg_test")
    rows = OUT / "steps.csv"
    for s in plan:
        if a.only and s["id"] != a.only:
            continue
        if (s["id"].startswith("p13_") or "_p13_" in s["id"]) and not a.p13:
            continue
        if a.main and s["id"].startswith(("p2_", "p1_", "p4_", "p5_", "p6_")):
            continue
        if s["id"].startswith(("p7_", "p8_", "p9_", "p10_", "p12_", "p13_", "p14_")) and not a.confirm_main:
            say(f"{s['id']}: not started - main R8 run needs the user's confirmation (--confirm-main)")
            break
        if s["done"]():
            say(f"{s['id']}: done (skipped)")
            if a.until and s["id"] == a.until:
                break
            continue
        if s["id"] not in NO_CACHE_NEEDED and r8_cache_builds_running():
            say(f"{s['id']}: waiting for the running cache builds to finish")
            while r8_cache_builds_running():
                time.sleep(60)
        if s["gpu"] and not a.no_wait and s["id"].startswith(("p6_", "p7_", "p9_", "p10_", "p13_")) and not a.main:
            if old_pipeline_busy():
                say(f"{s['id']}: waiting for the existing study pipeline (run_all) to finish - user decision")
            while old_pipeline_busy():
                time.sleep(120)
        if s["gpu"] and not a.no_wait:
            need = need_gb(s["id"]) + HEADROOM
            if gpu_free_gb() < need:
                say(f"{s['id']}: waiting for {need:.0f} GB free GPU memory (now {gpu_free_gb():.0f} GB; "
                    f"the existing pipeline keeps priority)")
            while gpu_free_gb() < need:
                time.sleep(60)
            time.sleep(5)
            if gpu_free_gb() < need:          # re-check: another job may have just started
                while gpu_free_gb() < need:
                    time.sleep(60)
        cmd = s["cmd"]() if callable(s["cmd"]) else s["cmd"]
        cmd = [str(x) for x in cmd]
        say(f"{s['id']}: start ({s['why']})")
        t0 = time.time()
        with (LOG / f"{s['id']}.log").open("a") as fh:
            fh.write(f"===== {time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime())} {' '.join(cmd)}\n"); fh.flush()
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(R8))
        dt = time.time() - t0
        new = not rows.exists()
        with rows.open("a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["step", "rc", "minutes", "finished_utc"])
            w.writerow([s["id"], rc, round(dt / 60, 1), time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())])
        if rc != 0 or not s["done"]():
            say(f"{s['id']}: FAILED (rc {rc}) - see {LOG / (s['id'] + '.log')}; stopping")
            sys.exit(1)
        say(f"{s['id']}: ok ({dt / 60:.1f} min)")
        if s["id"].startswith(("p6_screen_", "p6_sens_")):
            # disk: a finished short run only needs best.pt + history; its 5 GB resume state goes
            sub = "screen" if s["id"].startswith("p6_screen_") else "sens"
            ck = OUT / sub / s["id"].replace("p6_screen_", "screen_").replace("p6_sens_", "") / "checkpoint.pt"
            if ck.exists():
                ck.unlink(); say(f"{s['id']}: removed resume checkpoint {ck} (run complete)")
        if a.until and s["id"] == a.until:
            break
    say("all requested steps complete")


if __name__ == "__main__":
    main()

"""Export R9 final results for the study dashboard (5 Dec 2026).

Usage: python r9/scripts/r9_04_dashboard_export.py <out_dir>

Writes to the directory given as argv[1]:
  r9_results.csv      R9 ensemble, R9 best.pt, R8 FINAL per cohort (from outputs/r9/final_comparison/final_comparison.md)
  r9_paired.csv       R9 ensemble minus each comparator, paired, Holm-corrected p (same file)
  decision_points.csv R8 stack rows (outputs/r8/stack) + R9 + R8 stack rows (outputs/r9/stack), same schema as before
  r9_xai.csv          evidence maps vs expert masks, R9 (final_comparison.md) and R8 (outputs/r8/report/tables/xai.csv)
"""
import csv, json, re, sys
from pathlib import Path

ROOT = Path("/home/retfound-laft-xai-dr")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)

# ---------- final comparison markdown
md = (ROOT / "outputs/r9/final_comparison/final_comparison.md").read_text()
COH = {"EyePACS internal test": "EyePACS test", "Messidor-2": "Messidor-2", "IDRiD (all 516)": "IDRiD (516)",
       "IDRiD official test split (103)": "IDRiD official (103)", "FDR26": "FDR26"}
MOD = {"R9_ensemble": "R9 ensemble", "R9_best": "R9 best.pt", "R8_seed101": "R8 FINAL"}
num = lambda s: float(s.replace("+", "").replace("−", "-"))
ci = re.compile(r"([-+]?\d*\.\d+)\s*\[([-+]?\d*\.\d+)\s*[–,]\s*([-+]?\d*\.\d+)\]")

sections = re.split(r"^## ", md, flags=re.M)[1:]
res, paired, xai_r9 = [], [], []
for sec in sections:
    head, *lines = sec.splitlines()
    head = head.strip()
    rows = [l for l in lines if l.startswith("|") and not l.startswith("|---")]
    if head in COH:
        coh = COH[head]
        main = {}; ref = {}; pr = []
        for l in rows:
            c = [x.strip() for x in l.strip("|").split("|")]
            if c[0] in MOD and len(c) == 10:
                b = ci.match(c[2]); q = ci.match(c[3])
                rec = [float(x) for x in c[8].split("/")]
                main[c[0]] = dict(cohort=coh, model=MOD[c[0]], n=int(c[1]), balanced=num(b.group(1)), bal_lo=num(b.group(2)),
                                  bal_hi=num(b.group(3)), qwk=num(q.group(1)), qwk_lo=num(q.group(2)), qwk_hi=num(q.group(3)),
                                  f1=float(c[4]), acc=float(c[5]), ref_auc=float(c[6]), stdr_auc=float(c[7]),
                                  **{f"recall_g{g}": rec[g] for g in range(5)}, bias=num(c[9]))
            elif c[0] in MOD and len(c) == 4:
                ma, mall = [int(x) for x in c[2].split("/")]; fa, fall = [int(x) for x in c[3].split("/")]
                ref[c[0]] = dict(auto_coverage=float(c[1]), missed_auto=ma, missed_all=mall, false_auto=fa, false_all=fall)
            elif c[0] in MOD and len(c) == 7:
                b = ci.match(c[1]); q = ci.match(c[3])
                pr.append(dict(key=coh + "|" + MOD[c[0]], cohort=coh, comparator=MOD[c[0]], d_bal=num(b.group(1)),
                               d_bal_lo=num(b.group(2)), d_bal_hi=num(b.group(3)), p_bal=float(c[2]), d_qwk=num(q.group(1)),
                               d_qwk_lo=num(q.group(2)), d_qwk_hi=num(q.group(3)), p_qwk=float(c[4]), d_refauc=num(c[5]),
                               p_delong=float(c[6])))
        for k, v in main.items():
            v.update(ref.get(k, {})); res.append(v)
        paired += pr
    elif head.startswith("XAI"):
        NAMES = {"hires_gxi": "High-res gradient x input", "token_cam": "Last-block token CAM",
                 "lesion_ev": "Lesion-expert evidence", "random": "Random baseline"}
        for l in rows[1:]:
            c = [x.strip() for x in l.strip("|").split("|")]
            xai_r9.append(dict(model="R9", method=NAMES.get(c[0], c[0]), pointing=float(c[1]), aupr=float(c[2]), dice_topk=float(c[3])))

def write(name, rows):
    cols = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in cols: cols.append(k)
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); [w.writerow(r) for r in rows]
    print(name, len(rows), "rows")

write("r9_results.csv", res)
write("r9_paired.csv", paired)

xai = xai_r9[:]
with open(ROOT / "outputs/r8/report/tables/xai.csv") as f:
    for r in csv.DictReader(f):
        xai.append(dict(model="R8 FINAL", method=r["method"], pointing=float(r["pointing"]), aupr=float(r["aupr"]), dice_topk=float(r["dice_topk"])))
for r in xai: r["key"] = r["model"] + "|" + r["method"]
write("r9_xai.csv", [dict(key=r["key"], **{k: v for k, v in r.items() if k != "key"}) for r in xai])

# ---------- decision points from both stack_results.json files
COHL = {"validation_heldout": "EyePACS validation (held-out)", "internal": "EyePACS test", "messidor2": "Messidor-2",
        "idrid": "IDRiD (516)", "fdr26": "FDR26"}
OBJ = {"bal": "Balanced", "qwk": "QWK", "acc": "Accuracy"}
METH = {"decode": "Decode (baseline)", "avg": "R8+R9 average", "stack_lr": "Stacker: logistic", "stack_gbm": "Stacker: boosting"}
r4 = lambda v: None if v is None else round(float(v), 4)
dp = []
for run, path in (("R8", "outputs/r8/stack/stack_results.json"), ("R9 + R8", "outputs/r9/stack/stack_results.json")):
    d = json.loads((ROOT / path).read_text())
    sel = {o: v["variant"] for o, v in d["selected_on_validation"].items()}
    blocks = [("validation_heldout", d["validation_heldout_5fold"])] + [(k, v) for k, v in d["cohorts"].items()]
    for cid, blk in blocks:
        for variant, m in blk.items():
            if not isinstance(m, dict) or "@" not in variant: continue
            base, obj = variant.split("@")
            meth, models = re.match(r"(stack_lr|stack_gbm|decode|avg)_(.+)", base).groups()
            oci = m.get("objective_ci") or {}
            dl = next((v for k, v in m.items() if k.startswith("delta_vs_")), None) or {}
            dp.append(dict(key=f"{run}|{cid}|{variant}", run=run, cohort=COHL[cid], cohort_id=cid, variant=variant,
                           method=METH[meth], models=models.replace("+", " + "), objective=OBJ[obj],
                           balanced=r4(m["balanced"]), qwk=r4(m["qwk"]), f1=r4(m["f1"]), accuracy=r4(m["acc"]),
                           ref_auc=r4(m.get("auc_referable")), **{f"recall_g{g}": r4(m["recall"][g]) for g in range(5)},
                           obj_lo=r4(oci.get("lo")), obj_hi=r4(oci.get("hi")), delta=r4(dl.get("delta")),
                           delta_lo=r4(dl.get("lo")), delta_hi=r4(dl.get("hi")),
                           p=None if dl.get("p") is None else round(dl["p"], 3), selected=int(variant == sel[obj])))
write("decision_points.csv", dp)

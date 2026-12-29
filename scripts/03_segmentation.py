#!/usr/bin/env python3
"""Step 3: segmentation quality of the main methods (inference only) and the mask figure.

Part 1  Dice per structure (LV, RV, MYO; ED and ES) and LV volume errors for the saved models:
          U-Net (E2): v0, naive, pct_l3, replay_w1, ours_l0.3;  nnU-Net (E4): v0, naive, replay_w1, ours_l0.3
        -> <work>/results/SEG/per_patient_seg.csv, <work>/paper/table8_segmentation.csv,
           <work>/paper/tableS6_segmentation_per_vendor.csv
Part 2  Figure 4: one held-out old patient chosen by a fixed rule -- U-Net, all vendors and seeds, the cases
        correct with f0 and GUARD and wrong with replay; the median case by |EF(replay) - EF(expert)|.

Usage:
  python scripts/03_segmentation.py --acdc "data/ACDC/database"
  python scripts/03_segmentation.py --tables_only
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guard import config as C  # noqa: E402
from guard.data import Data  # noqa: E402
from guard.evaluation import segmentation_metrics  # noqa: E402
from guard.figures import fig_masks  # noqa: E402
from guard.models import load_model  # noqa: E402
from guard.training import get_deployed, predict  # noqa: E402

METHODS = {"unet": ["v0", "naive", "pct_l3", "replay_w1", "ours_l0.3"], "nnunet": ["v0", "naive", "replay_w1", "ours_l0.3"]}
NET = {"unet": "U-Net", "nnunet": "nnU-Net"}
STRUCT = ["LV", "RV", "MYO"]


def model_state(arch, vendor, seed, recipe, data, models_dir):
    if recipe == "v0":
        return get_deployed(arch, seed, data, models_dir)
    f = models_dir / arch / vendor / f"{recipe}_s{seed}.pt"
    return torch.load(f, map_location=C.DEVICE)["sd"] if f.exists() else None


def run_metrics(data, work, archs, seeds):
    out = work / "results" / "SEG"
    out.mkdir(parents=True, exist_ok=True)
    table = out / "per_patient_seg.csv"
    done = set()
    if table.exists():
        prev = pd.read_csv(table, usecols=["arch", "scenario", "seed", "recipe"])
        done = set(zip(prev.arch, prev.scenario, prev.seed, prev.recipe))
    t0 = time.time()
    for arch in archs:
        for vendor in C.UPDATE_VENDORS:
            cohorts = {k: v for k, v in data.cohorts(vendor).items() if k in ("old", "new_test", "ref")}
            for seed in seeds:
                for recipe in METHODS[arch]:
                    if (arch, vendor, seed, recipe) in done:
                        continue
                    state = model_state(arch, vendor, seed, recipe, data, work / "models")
                    if state is None:
                        print(f"  [skip] {arch} {vendor} seed {seed} {recipe}: no saved model")
                        continue
                    model = load_model(arch, state)
                    rows = [dict(arch=arch, scenario=vendor, seed=seed, recipe=recipe, cohort=c, pid=p["pid"],
                                 **segmentation_metrics(model, p)) for c, ps in cohorts.items() for p in ps]
                    pd.DataFrame(rows).to_csv(table, mode="a", header=not table.exists(), index=False)
                    print(f"  {arch:6s} vendor {vendor} seed {seed} {recipe:10s} done ({time.time() - t0:.0f}s)")
    return table


def make_tables(work):
    S = pd.read_csv(work / "results" / "SEG" / "per_patient_seg.csv")
    for s in STRUCT:
        S[f"dice_{s}"] = (S[f"dice_{s}_ED"] + S[f"dice_{s}_ES"]) / 2
    S["EDV_err"], S["ESV_err"] = (S.EDV - S.EDV_gt).abs(), (S.ESV - S.ESV_gt).abs()
    cols = [f"dice_{s}" for s in STRUCT] + ["EDV_err", "ESV_err"]
    out = work / "paper"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for arch, recipes in METHODS.items():
        for recipe in recipes:
            g = S[(S.arch == arch) & (S.recipe == recipe)]
            if g.empty:
                continue
            row = dict(network=NET[arch], method=C.NAMES[recipe])
            for cohort, lab in (("old", "old"), ("new_test", "new")):
                per_vendor = g[g.cohort == cohort].groupby("scenario")[cols].mean()   # mean over vendors
                for c in cols:
                    row[f"{c}_{lab}"] = per_vendor[c].mean() * (100 if c.startswith("dice") else 1)
            rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(out / "table8_segmentation.csv", index=False)
    full = S.groupby(["arch", "scenario", "recipe", "cohort"])[cols].mean().reset_index()
    full[[f"dice_{s}" for s in STRUCT]] *= 100
    full.to_csv(out / "tableS6_segmentation_per_vendor.csv", index=False)
    print(T.round(1).to_string(index=False))


def make_figure(data, work):
    E2 = pd.read_csv(work / "results" / "E2" / "per_patient.csv")
    piv = E2[E2.cohort == "old"].pivot_table(index=["scenario", "seed", "pid"], columns="recipe",
                                             values=["ok_any", "EF", "EF_gt"], aggfunc="first")
    cand = piv[(piv[("ok_any", "v0")] == True) & (piv[("ok_any", "ours_l0.3")] == True)  # noqa: E712
               & (piv[("ok_any", "replay_w1")] == False)]  # noqa: E712
    if cand.empty:
        print("[figure 4] no case meets the selection rule")
        return
    dev = (cand[("EF", "replay_w1")] - cand[("EF_gt", "v0")]).abs().sort_values()
    vendor, seed, pid = dev.index[(len(dev) - 1) // 2]                 # the median case
    seed = int(seed)
    patient = {p["pid"]: p for p in data.old}[pid]
    masks = {"Expert": (patient["ED"][1].astype(np.int16), patient["ES"][1].astype(np.int16))}
    efs = {"Expert": float(piv.loc[(vendor, seed, pid), ("EF_gt", "v0")])}
    for recipe, label in (("v0", "Before update"), ("replay_w1", "Replay"), ("ours_l0.3", "GUARD")):
        model = load_model("unet", model_state("unet", vendor, seed, recipe, data, work / "models"))
        masks[label] = (predict(model, patient["ED"][0]), predict(model, patient["ES"][0]))
        efs[label] = float(piv.loc[(vendor, seed, pid), ("EF", recipe)])
    out = work / "paper"
    out.mkdir(parents=True, exist_ok=True)
    z = fig_masks(patient, masks, efs, out)
    info = dict(patient=pid, update_vendor=vendor, seed=seed, slice=z, n_candidates=int(len(cand)), EF=efs,
                rule="U-Net, all vendors and seeds; old-patient cases correct with f0 and GUARD, wrong with replay; "
                     "median case by |EF(replay) - EF(expert)|")
    (out / "fig4_masks.json").write_text(json.dumps(info, indent=2))
    print(f"Figure 4: {pid}, vendor {vendor}, seed {seed}, slice {z} ({len(cand)} candidate cases)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acdc", default=None)
    ap.add_argument("--work", default="work")
    ap.add_argument("--splits", default="splits/splits.json")
    ap.add_argument("--archs", default="unet,nnunet")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--tables_only", action="store_true", help="re-make the tables from the stored csv")
    a = ap.parse_args()
    work = Path(a.work)
    if not a.tables_only:
        if not a.acdc:
            raise SystemExit("--acdc is needed (or use --tables_only)")
        data = Data(a.acdc, work, a.splits)
        run_metrics(data, work, a.archs.split(","), [int(s) for s in a.seeds.split(",")])
    make_tables(work)
    if not a.tables_only:
        make_figure(data, work)


if __name__ == "__main__":
    main()

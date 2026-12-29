#!/usr/bin/env python3
"""Step 2: train the deployed models f0 and all updates of one experiment, and evaluate every model.

  E2  main comparison, U-Net, vendors A/B/C, seeds 0-4: naive, replay (w 0.5/1/2), PCT (0.3/1/3),
      GUARD (lambda 0.1/0.3/1) + 9 weight interpolations between f0 and the naive update (no training)
  E3  component analysis, U-Net, vendor A, seeds 0-4: risk sampling only, penalty only, loss-based sampling
  E4  replication, nnU-Net architecture, vendors A/B/C, seeds 0-4: naive, replay (w 1/2), GUARD (lambda 0.3/1)

Every model is evaluated on the cohorts old (70), new_test, new_val, ref (vendor D) and old_train (80).
Output  <work>/results/<EXP>/per_patient.csv   one row per patient x model (the run can be resumed)
        <work>/models/<arch>/v0_s<seed>.pt, <work>/models/<arch>/<vendor>/<recipe>_s<seed>.pt

Usage:
  python scripts/02_train_and_evaluate.py --exp E2 --acdc "data/ACDC/database"
  python scripts/02_train_and_evaluate.py --exp E2 --acdc "data/ACDC/database" --vendors A --seeds 0
  python scripts/02_train_and_evaluate.py --exp E3 --acdc "data/ACDC/database"
  python scripts/02_train_and_evaluate.py --exp E4 --acdc "data/ACDC/database"
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guard import config as C  # noqa: E402
from guard.data import Data  # noqa: E402
from guard.evaluation import evaluate_cohorts  # noqa: E402
from guard.models import load_model  # noqa: E402
from guard.training import get_deployed, interpolate, old_patient_bank, to_tensors, train_update  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, choices=list(C.EXPERIMENTS))
    ap.add_argument("--acdc", required=True)
    ap.add_argument("--work", default="work")
    ap.add_argument("--splits", default="splits/splits.json")
    ap.add_argument("--vendors", default=None, help="subset, e.g. A or A,B")
    ap.add_argument("--seeds", default=None, help="subset, e.g. 0,1")
    ap.add_argument("--v0_iters", type=int, default=C.V0_ITERS)
    ap.add_argument("--update_iters", type=int, default=C.UPDATE_ITERS)
    ap.add_argument("--batch", type=int, default=C.BATCH, help="new-site slices per iteration (paper: 32)")
    ap.add_argument("--redo", default=None, help="recipes to delete and retrain, e.g. ours_l0.3,ours_l1")
    a = ap.parse_args()
    E = C.EXPERIMENTS[a.exp]
    vendors = a.vendors.split(",") if a.vendors else E["vendors"]
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else E["seeds"]
    arch = E["arch"]
    work = Path(a.work)
    out_dir, models_dir = work / "results" / a.exp, work / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device {C.DEVICE} | {a.exp} | {arch} | vendors {vendors} | seeds {seeds}")

    data = Data(a.acdc, work, a.splits)
    table = out_dir / "per_patient.csv"
    if a.redo:
        redo = a.redo.split(",")
        if table.exists():
            rows = pd.read_csv(table)
            keep = ~(rows.recipe.isin(redo) & rows.scenario.isin(vendors) & rows.seed.isin(seeds))
            rows[keep].to_csv(table, index=False)
        for v in vendors:
            for s in seeds:
                for r in redo:
                    (models_dir / arch / v / f"{r}_s{s}.pt").unlink(missing_ok=True)
    done = set()
    if table.exists():
        prev = pd.read_csv(table, usecols=["scenario", "seed", "recipe"])
        done = set(zip(prev.scenario, prev.seed, prev.recipe))

    t0 = time.time()
    for vendor in vendors:
        cohorts = data.cohorts(vendor)
        new_data = to_tensors(data.update_train(vendor))
        vdir = models_dir / arch / vendor
        vdir.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            todo = (["v0"] if a.exp != "E3" else []) + E["recipes"] + [f"interp_a{x:g}" for x in E["interp"]]
            todo = [r for r in todo if (vendor, seed, r) not in done]
            if not todo:
                continue
            print(f"\n=== {a.exp} | {arch} | update with vendor {vendor} | seed {seed} | {len(todo)} models ===")
            v0_state = get_deployed(arch, seed, data, models_dir, iters=a.v0_iters, batch=a.batch)
            bank, naive_state = None, None
            for recipe in todo:
                sec_per_iter = 0.0
                if recipe == "v0":
                    state = v0_state
                elif recipe.startswith("interp_a"):
                    if naive_state is None:
                        naive_state = torch.load(vdir / f"naive_s{seed}.pt", map_location=C.DEVICE)["sd"]
                    state = interpolate(v0_state, naive_state, float(recipe[len("interp_a"):]))
                else:
                    f = vdir / f"{recipe}_s{seed}.pt"
                    if f.exists():
                        obj = torch.load(f, map_location=C.DEVICE)
                        state, sec_per_iter = obj["sd"], obj["sec_per_iter"]
                    else:
                        if bank is None:
                            bank = old_patient_bank(load_model(arch, v0_state), data.old_train)
                        state, sec_per_iter = train_update(recipe, arch, v0_state, seed, new_data, bank,
                                                           iters=a.update_iters, batch=a.batch)
                        torch.save({"sd": state, "sec_per_iter": sec_per_iter}, f)
                    if recipe == "naive":
                        naive_state = state
                ev = evaluate_cohorts(load_model(arch, state), cohorts)
                ev.assign(exp=a.exp, arch=arch, scenario=vendor, seed=seed, recipe=recipe,
                          sec_per_iter=sec_per_iter).to_csv(table, mode="a", header=not table.exists(), index=False)
                done.add((vendor, seed, recipe))
                print(f"    {recipe:20s} evaluated ({time.time() - t0:.0f}s)")
    print(f"\nSaved {table.resolve()}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Quick check that every code path runs (CPU, a few minutes), on the synthetic data of make_synthetic_data.py.

Covers: data loading and splits, f0 for both architectures, every kind of update recipe (naive, replay, PCT,
GUARD with guideline-risk sampling and the safe-zone penalty, loss-based sampling, penalty only), weight
interpolation, per-patient evaluation, segmentation metrics, Figure 4, the certificate and the bootstrap.
The models are trained for a handful of iterations, so the numbers are meaningless; only the code is tested.

Usage:
  python tests/make_synthetic_data.py --out tests/synthetic
  python scripts/01_prepare_data.py --acdc tests/synthetic/ACDC/database --mnms tests/synthetic/MnM \
         --work tests/work --splits tests/work/splits.json
  python tests/smoke_test.py --work tests/work
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guard import certificate as cert  # noqa: E402
from guard import guideline as gl  # noqa: E402
from guard import stats as st  # noqa: E402
from guard.data import Data  # noqa: E402
from guard.evaluation import evaluate_cohorts, segmentation_metrics  # noqa: E402
from guard.figures import fig_masks  # noqa: E402
from guard.models import load_model  # noqa: E402
from guard.training import (interpolate, old_patient_bank, predict, to_tensors, train_deployed,  # noqa: E402
                            train_update)


def check(name, condition):
    print(f"  [{'ok' if condition else 'FAILED'}] {name}")
    if not condition:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="tests/work")
    ap.add_argument("--acdc", default="tests/synthetic/ACDC/database")
    a = ap.parse_args()
    work = Path(a.work)
    data = Data(a.acdc, work, work / "splits.json")

    print("guideline")
    check("decisions", gl.decide(30) == ("reduced", "ICD") and gl.decide(38) == ("reduced", "noICD")
          and gl.decide(40.5) == ("mildly_reduced", "noICD") and gl.decide(50) == ("preserved", "noICD")
          and gl.decide(np.nan) == ("NA", "NA"))
    check("safe zone (43.4 -> (40, 48.4])", np.allclose(gl.safe_zone(43.4, "mildly_reduced", "noICD"), (40, 48.4)))
    check("safe zone (33.9 -> [28.9, 35])", np.allclose(gl.safe_zone(33.9, "reduced", "ICD"), (28.9, 35)))
    check("certificate: n=49 allows 1 harmed", cert.max_certifiable_flips(49) == 1
          and abs(cert.binomial_p(1, 49) - 0.0369) < 1e-3)

    print("training (a few iterations only)")
    small = dict(iters=3, batch=2)
    states = {}
    for arch in ("unet", "nnunet"):
        states[arch] = train_deployed(arch, data.old_train, data.val[:2], seed=0, **small)
        check(f"f0 {arch}", isinstance(states[arch], dict))
    new = to_tensors(data.update_train("A"))
    bank = old_patient_bank(load_model("unet", states["unet"]), data.old_train[:6])
    check("old-patient bank has safe zones", all(p["L"] <= p["H"] for p in bank))
    trained = {}
    for recipe in ("naive", "replay_w1", "pct_l3", "ours_l0.3", "abl_loss_selection", "abl_penalty_only"):
        trained[recipe], spi = train_update(recipe, "unet", states["unet"], 0, new, bank, refresh=2, **small)
        check(f"update {recipe}", spi > 0)
    s, _ = train_update("ours_l0.3", "nnunet", states["nnunet"], 0, new,
                        old_patient_bank(load_model("nnunet", states["nnunet"]), data.old_train[:4]), refresh=2, **small)
    check("update ours_l0.3 with the nnU-Net architecture", isinstance(s, dict))
    mid = interpolate(states["unet"], trained["naive"], 0.5)
    check("weight interpolation", set(mid) == set(states["unet"]))

    print("evaluation")
    cohorts = {k: v[:2] for k, v in data.cohorts("A").items()}
    ev = evaluate_cohorts(load_model("unet", trained["ours_l0.3"]), cohorts)
    check("per-patient rows and columns", len(ev) == sum(len(v) for v in cohorts.values())
          and {"ok_any", "outside_zone", "EF_err_f"} <= set(ev.columns))
    check("expert EF finite", np.isfinite(ev.EF_gt).all())
    row = segmentation_metrics(load_model("unet", trained["replay_w1"]), data.old[0])
    check("segmentation metrics", {"dice_LV_ED", "EDV_gt"} <= set(row))
    p = data.old[0]
    masks = {"Expert": (p["ED"][1], p["ES"][1])}
    efs = {"Expert": 45.0}
    for label, recipe in (("Before update", "naive"), ("Replay", "replay_w1"), ("GUARD", "ours_l0.3")):
        m = load_model("unet", trained[recipe])
        masks[label] = (predict(m, p["ED"][0]), predict(m, p["ES"][0]))
        efs[label] = 44.0
    (work / "paper").mkdir(parents=True, exist_ok=True)
    fig_masks(p, masks, efs, work / "paper")
    check("Figure 4 written", (work / "paper" / "fig4_masks.pdf").exists())

    print("release and statistics (on a fabricated per-patient table)")
    rng = np.random.default_rng(0)
    rows = []
    for v in "ABC":
        for seed in (0, 1):
            for recipe in ("v0", "naive", "replay_w1", "ours_l0.3"):
                for cohort, n in (("old", 20), ("old_train", 10), ("new_test", 8), ("new_val", 3), ("ref", 6)):
                    for i in range(n):
                        ef_gt = rng.uniform(25, 65)
                        ef = ef_gt + rng.normal(0, 3 if recipe == "v0" else 5)
                        lo, hi = gl.safe_zone(ef_gt, *gl.decide(ef_gt))
                        rows.append(dict(scenario=v, seed=seed, recipe=recipe, cohort=cohort, pid=f"p{cohort}{i:03d}",
                                         EF=ef, EF_gt=ef_gt, EF_err_f=abs(ef - ef_gt), dice=0.9,
                                         ok_any=gl.decide(ef) == gl.decide(ef_gt),
                                         ok_icd=gl.decide(ef)[1] == gl.decide(ef_gt)[1],
                                         outside_zone=gl.outside_zone(ef, lo, hi), sec_per_iter=0.1,
                                         dist_line_gt=gl.distance_to_threshold(ef_gt),
                                         cat=gl.decide(ef)[0], icd=gl.decide(ef)[1],
                                         cat_gt=gl.decide(ef_gt)[0], icd_gt=gl.decide(ef_gt)[1]))
    D = pd.DataFrame(rows)
    runs = cert.release_simulation(D, n_splits=5)
    check("release simulation", set(runs.rule) == set(cert.RULES))
    _, W = cert.train_then_certify(D, n_splits=5)
    check("train then certify", len(W) == 3 * 3 * 2)
    est, lo, hi, p = st.pooled(D, "ours_l0.3", "replay_w1", "zone", 50, rng)
    check("hierarchical bootstrap", lo <= est <= hi and 0 <= p <= 1)
    check("summary table", len(st.summary(D, ["v0", "naive", "ours_l0.3"])) == 3)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()

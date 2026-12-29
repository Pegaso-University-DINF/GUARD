#!/usr/bin/env python3
"""Step 6 (optional): compare a new training run with the reference results of the paper.

GPU training is not bit-for-bit reproducible, so a fresh run gives results close to, but not identical with,
the paper. This script shows how close: per method and update vendor it compares harm, safe-zone violations,
new-site EF error and decision accuracy, and per patient the agreement of EF values and guideline decisions.
Only (vendor, seed, method) combinations present in both files are compared, so a partial run (for example
one vendor and one seed) can be checked.

Usage:
  python scripts/06_compare_with_reference.py --new work/results/E2/per_patient.csv \
                                              --reference results_paper/E2/per_patient.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guard import stats as st  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", required=True)
    ap.add_argument("--reference", required=True)
    a = ap.parse_args()
    N, R = pd.read_csv(a.new), pd.read_csv(a.reference)
    keys = ["scenario", "seed", "recipe"]
    common = N[keys].drop_duplicates().merge(R[keys].drop_duplicates())
    N, R = N.merge(common), R.merge(common)
    print(f"Comparing {len(common)} (vendor, seed, method) combinations present in both files.\n")

    rows = []
    for v in sorted(common.scenario.unique()):
        recipes = sorted(set(common[common.scenario == v].recipe))
        sn = st.summary(N[N.scenario == v], recipes)
        sr = st.summary(R[R.scenario == v], recipes)
        for r in recipes:
            rows.append(dict(vendor=v, method=r,
                             harm_new=sn.loc[r, "harm_pct"], harm_ref=sr.loc[r, "harm_pct"],
                             zone_new=sn.loc[r, "outside_zone_pct"], zone_ref=sr.loc[r, "outside_zone_pct"],
                             new_err_new=sn.loc[r, "new_EF_err"], new_err_ref=sr.loc[r, "new_EF_err"],
                             acc_new=sn.loc[r, "all_acc_pct"], acc_ref=sr.loc[r, "all_acc_pct"]))
    T = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("Per method (percent; new-site error in EF points):")
        print(T.round(2).to_string(index=False))

    m = N.merge(R, on=["scenario", "seed", "recipe", "cohort", "pid"], suffixes=("_new", "_ref"))
    ok = np.isfinite(m.EF_new) & np.isfinite(m.EF_ref)
    print(f"\nPer patient ({len(m)} rows): expert EF identical: {np.allclose(m.EF_gt_new, m.EF_gt_ref)}; "
          f"predicted EF correlation r = {np.corrcoef(m.EF_new[ok], m.EF_ref[ok])[0, 1]:.3f}, "
          f"median |difference| = {np.median(np.abs(m.EF_new[ok] - m.EF_ref[ok])):.2f} EF points; "
          f"same guideline decision in {100 * (m.ok_any_new == m.ok_any_ref).mean():.1f}% of rows.")
    print("Expert EF must be identical (same data and preprocessing); predicted values differ slightly because "
          "GPU training is not deterministic.")


if __name__ == "__main__":
    main()

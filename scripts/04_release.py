#!/usr/bin/env python3
"""Step 4: release simulations (no training; CPU, a few minutes). Uses the U-Net results of E2.

(a) Release rules (Table 9a, Figure 5A): best validation Dice, observed flip count without a test, always
    replay, the GUARD certificate (and an oracle, for reference) choose from the same pool of candidates
    (all E2 updates and the nine interpolations), over 200 random audit/test splits of the 70 held-out old
    patients per vendor and seed. A release is harmful if it harms more than 10% of the unseen patients.
(b) Train then certify (Table 9b, Figure 5B): the full naive, replay or GUARD update is certified (released)
    or not (f0 kept), on the same splits for every method. Primary comparison, fixed in advance: new-site EF
    error after the release decision, GUARD vs replay (hierarchical bootstrap).

Output  <work>/results/release/*.csv, train_then_certify_verdict.txt

Usage:  python scripts/04_release.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guard import config as C  # noqa: E402
from guard.certificate import PIPELINES, release_simulation, summarize_releases, train_then_certify  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work")
    ap.add_argument("--n_splits", type=int, default=C.N_SPLITS)
    ap.add_argument("--n_boot", type=int, default=5000)
    a = ap.parse_args()
    work = Path(a.work)
    out = work / "results" / "release"
    out.mkdir(parents=True, exist_ok=True)
    D = pd.read_csv(work / "results" / "E2" / "per_patient.csv")

    # ---------------------------------------------------------------- (a) release rules
    runs = release_simulation(D, C.EPS, C.DELTA_CERT, C.AUDIT_FRACTION, a.n_splits, seed=0)
    runs.to_csv(out / "release_rules_runs.csv", index=False)
    T = summarize_releases(runs, "rule")
    Tv = summarize_releases(runs, ["vendor", "rule"]).reset_index()
    T.to_csv(out / "release_rules.csv")
    Tv.to_csv(out / "release_rules_per_vendor.csv", index=False)
    print("Release rules (all vendors, seeds and splits):\n" + T.round(3).to_string())

    # ---------------------------------------------------------------- (b) train then certify
    R, W = train_then_certify(D, C.EPS, C.DELTA_CERT, C.AUDIT_FRACTION, a.n_splits)
    R.to_csv(out / "train_then_certify_runs.csv", index=False)

    def tab(g):
        return pd.Series(dict(release_rate_pct=100 * g.released.mean(), harmful_release_pct=100 * g.violation.mean(),
                              new_EF_err=g.new_EF_err.mean(), new_acc=g.new_acc.mean(), ref_acc=g.ref_acc.mean()))
    S = R.groupby("pipeline")[list(R.columns)].apply(tab).reindex(list(PIPELINES))
    S.to_csv(out / "train_then_certify.csv")
    R.groupby(["vendor", "pipeline"])[list(R.columns)].apply(tab).to_csv(out / "train_then_certify_per_vendor.csv")
    print("\nTrain then certify:\n" + S.round(3).to_string())

    # primary comparison: per new-site test patient, the expected error after the release decision
    vendors, seeds = sorted(D.scenario.unique()), sorted(D.seed.unique())

    def error_after_release(pipeline, vendor):
        recipe, m = PIPELINES[pipeline], []
        for s in seeds:
            g = D[(D.scenario == vendor) & (D.seed == s) & (D.cohort == "new_test")]
            e_update = g[g.recipe == recipe].sort_values("pid").EF_err_f.values
            e_v0 = g[g.recipe == "v0"].sort_values("pid").EF_err_f.values
            w = W[(pipeline, vendor, s)]                    # share of splits in which the update is released
            m.append(w * e_update + (1 - w) * e_v0)
        return np.vstack(m)

    rng = np.random.default_rng(2026)
    lines = []
    for label, (x, y) in (("PRIMARY", ("ours", "replay")), ("secondary", ("ours", "naive"))):
        Dd = {v: error_after_release(x, v) - error_after_release(y, v) for v in vendors}
        est = np.mean([Dd[v].mean() for v in vendors])
        bs = []
        for _ in range(a.n_boot):
            si = rng.integers(0, len(seeds), len(seeds))
            bs.append(np.mean([Dd[v][np.ix_(si, rng.integers(0, Dd[v].shape[1], Dd[v].shape[1]))].mean()
                               for v in vendors]))
        bs = np.array(bs)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        p = min(1.0, 2 * min((bs >= 0).mean(), (bs <= 0).mean()))
        lines.append(f"{label}: new-site EF error after the release decision, {x} - {y} = {est:+.3f} EF points "
                     f"[95% CI {lo:+.3f}, {hi:+.3f}], p = {p:.3f}")
    lines.append("Release rate: " + ", ".join(f"{k} {S.loc[k, 'release_rate_pct']:.1f}%" for k in PIPELINES))
    lines.append("Harmful releases: " + ", ".join(f"{k} {S.loc[k, 'harmful_release_pct']:.1f}%" for k in PIPELINES))
    (out / "train_then_certify_verdict.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nSaved in {out.resolve()}")


if __name__ == "__main__":
    main()

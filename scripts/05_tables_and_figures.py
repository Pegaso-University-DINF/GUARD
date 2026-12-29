#!/usr/bin/env python3
"""Step 5: every table and figure of the paper from the per-patient result files (no training; CPU, minutes).

Reads   <work>/results/E2|E3|E4/per_patient.csv, <work>/results/release/*, <work>/paper/table8_segmentation.csv
Writes  <work>/paper/  (file names follow the paper's numbering)
  table3_cohorts.csv            Table 3   cohorts and their roles
  table4_problem.csv            Table 4   naive updates harm old patients
  table5_unet.csv               Table 5   U-Net: all update methods (+ table5_unet_differences.csv)
  table6_nnunet.csv             Table 6   nnU-Net architecture (+ differences, confirmatory tests)
  table7_components.csv         Table 7   component analysis (+ differences)
  table8_segmentation.csv       Table 8   (made by 03_segmentation.py; the old-patient EF error is added here)
  table9_release.csv            Table 9   release rules and train-then-certify
  table10_release_report.csv    Table 10  example release report (+ table10_release_report.json)
  tableS1 ... tableS9           Supplementary Tables S1, S3, S4, S5, S7, S8, S9 (S2 = settings, S6 = 03_segmentation.py)
  fig2_effects, fig3_safezone, fig5_release, figS1_tradeoff (.pdf, .png, .tif)
  all_differences.csv, key_numbers.txt

The bootstrap is run in a fixed order with one random generator (seed 2027), so the confidence intervals are
reproduced exactly from the same per-patient files.

Usage:  python scripts/05_tables_and_figures.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guard import config as C  # noqa: E402
from guard import figures as F  # noqa: E402
from guard import stats as st  # noqa: E402
from guard.certificate import RULE_NAMES, max_certifiable_flips, release_report  # noqa: E402

pd.set_option("display.width", 250, "display.max_columns", 40)
NAMES = C.NAMES


def ci(e, lo, hi, p=None, d=2):
    return f"{e:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]" + (" *" if p is not None and p < 0.05 else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work")
    ap.add_argument("--splits", default="splits/splits.json")
    ap.add_argument("--n_boot", type=int, default=5000)
    a = ap.parse_args()
    work = Path(a.work)
    res, out = work / "results", work / "paper"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2027)
    key, R = [], []

    D2 = st.add_tolerance_columns(pd.read_csv(res / "E2" / "per_patient.csv"))
    D3 = st.add_tolerance_columns(pd.read_csv(res / "E3" / "per_patient.csv"))
    D4 = st.add_tolerance_columns(pd.read_csv(res / "E4" / "per_patient.csv"))
    D3A = pd.concat([D2[(D2.scenario == "A") & D2.recipe.isin(["v0", "replay_w1", "ours_l0.3"])], D3],
                    ignore_index=True)

    # ------------------------------------------------------------------ Table 3: cohorts
    splits = json.loads(Path(a.splits).read_text()) if Path(a.splits).exists() else {}
    v0 = D2[(D2.recipe == "v0") & (D2.seed == D2.seed.min())]
    n = lambda v, c: v0[(v0.scenario == v) & (v0.cohort == c)].pid.nunique()  # noqa: E731
    v1 = sorted(D2.scenario.unique())[0]
    rows = [dict(cohort="ACDC training", patients=n(v1, "old_train"), role="trains f0; rehearsed during updates"),
            dict(cohort="ACDC validation + test (old patients)", patients=n(v1, "old"), role="harm, safe zone, audit")]
    for v in sorted(D2.scenario.unique()):
        rows += [dict(cohort=f"M&Ms vendor {v} ({C.VENDOR_NAMES[v]}) update training",
                      patients=len(splits[v]["update_train"]) if v in splits else np.nan, role="new-site training"),
                 dict(cohort=f"M&Ms vendor {v} validation", patients=n(v, "new_val"), role="ranks certified candidates"),
                 dict(cohort=f"M&Ms vendor {v} test", patients=n(v, "new_test"), role="new-site performance")]
    rows.append(dict(cohort="M&Ms vendor D (Canon)", patients=n(v1, "ref"), role="untouched site"))
    pd.DataFrame(rows).to_csv(out / "table3_cohorts.csv", index=False)

    # ------------------------------------------------------------------ Table 4: the problem
    rows = []
    for net, D in (("U-Net", D2), ("nnU-Net", D4)):
        noise = st.seed_variation(D)
        for v in sorted(D.scenario.unique()):
            T = st.summary(D[D.scenario == v], ["v0", "naive"])
            rows.append(dict(network=net, update_vendor=v, naive_harm_pct=T.loc["naive", "harm_pct"],
                             seed_variation_pct=noise, old_acc_before=T.loc["v0", "old_acc_pct"],
                             old_acc_after=T.loc["naive", "old_acc_pct"], new_EF_err_before=T.loc["v0", "new_EF_err"],
                             new_EF_err_after=T.loc["naive", "new_EF_err"]))
        key.append(f"Seed variation {net}: {noise:.2f}%")
    T4 = pd.DataFrame(rows)
    T4.to_csv(out / "table4_problem.csv", index=False)

    # ------------------------------------------------------------------ paired comparisons
    def compare(D, net, pairs, metrics, confirmatory=()):
        for x, y in pairs:
            for m in metrics:
                e, lo, hi, p = st.pooled(D, x, y, m, a.n_boot, rng)
                R.append(dict(network=net, a=x, b=y, metric=m, est=e, lo=lo, hi=hi, p=p,
                              confirmatory=(x, y, m) in confirmatory))
                key.append(f"{net} {NAMES[x]} vs {NAMES[y]} [{m}]: {ci(e, lo, hi)} p={p:.3f}")

    def diff_table(net, pairs, metrics):
        Q = pd.DataFrame([r for r in R if r["network"] == net])
        rows = []
        for x, y in pairs:
            row = {"comparison": f"{NAMES[x]} vs {NAMES[y]}"}
            for m in metrics:
                q = Q[(Q.a == x) & (Q.b == y) & (Q.metric == m)].iloc[0]
                row[m] = ci(q.est, q.lo, q.hi, q.p)
            rows.append(row)
        return pd.DataFrame(rows)

    cols = ["method", "harm_pct", "icd_harm_pct", "outside_zone_pct", "new_EF_err", "all_acc_pct",
            "vendorD_acc_pct", "ms_per_iter"]
    mets = ["harm", "zone", "allacc", "gain"]

    # Table 5: U-Net
    pairs5 = [("ours_l0.3", "naive"), ("ours_l0.3", "pct_l3"), ("ours_l0.3", "replay_w1"), ("ours_l1", "replay_w2")]
    T5 = st.summary(D2, ["v0", "naive", "pct_l3", "replay_w1", "replay_w2", "ours_l0.3", "ours_l1"])
    compare(D2, "U-Net", pairs5, mets)
    T5[cols].to_csv(out / "table5_unet.csv")
    diff_table("U-Net", pairs5, mets).to_csv(out / "table5_unet_differences.csv", index=False)

    # Table 6: nnU-Net + confirmatory tests (fixed before the nnU-Net runs; Holm over the two tests)
    pairs6 = [("ours_l0.3", "naive"), ("ours_l0.3", "replay_w1"), ("ours_l1", "replay_w2")]
    confirm = {("ours_l0.3", "replay_w1", "zone"), ("ours_l0.3", "replay_w1", "allacc")}
    T6 = st.summary(D4, ["v0", "naive", "replay_w1", "replay_w2", "ours_l0.3", "ours_l1"])
    compare(D4, "nnU-Net", pairs6, mets, confirm)
    T6[cols].to_csv(out / "table6_nnunet.csv")
    diff_table("nnU-Net", pairs6, mets).to_csv(out / "table6_nnunet_differences.csv", index=False)
    Q = pd.DataFrame([r for r in R if r["confirmatory"]]).sort_values("metric", ascending=False)
    Q["p_holm"] = st.holm(Q.p.values)
    favourable = np.where(Q.metric == "zone", Q.est < 0, Q.est > 0)
    Q["verdict"] = np.where((Q.p_holm < 0.05) & favourable, "confirmed", "not confirmed")
    Q.assign(test=Q.metric.map({"zone": "1: old patients outside safe zone", "allacc": "2: decision accuracy, all"})
             )[["test", "est", "lo", "hi", "p", "p_holm", "verdict"]].to_csv(out / "table6_confirmatory.csv", index=False)
    key += [f"Confirmatory {r.metric}: {ci(r.est, r.lo, r.hi)}, p_holm={r.p_holm:.3f}, {r.verdict}"
            for r in Q.itertuples()]

    # Table 7: component analysis (U-Net, vendor A)
    pairs7 = [("abl_selection_only", "abl_loss_selection"), ("abl_selection_only", "replay_w1"),
              ("abl_penalty_only", "replay_w1"), ("ours_l0.3", "replay_w1")]
    T7 = st.summary(D3A, ["replay_w1", "abl_loss_selection", "abl_selection_only", "abl_penalty_only", "ours_l0.3"])
    compare(D3A, "U-Net vendor A", pairs7, ["harm", "zone", "oldacc", "gain"])
    T7[["method", "harm_pct", "outside_zone_pct", "new_EF_err", "vendorD_acc_pct"]].to_csv(out / "table7_components.csv")
    diff_table("U-Net vendor A", pairs7, ["harm", "zone", "oldacc", "gain"]).to_csv(
        out / "table7_components_differences.csv", index=False)

    # Table 8: add the old-patient EF error to the segmentation table
    f8 = out / "table8_segmentation.csv"
    if f8.exists():
        T8 = pd.read_csv(f8)
        ef_err = {("U-Net", NAMES[r]): T5.loc[r, "old_EF_err"] for r in ["v0", "naive", "pct_l3", "replay_w1", "ours_l0.3"]}
        ef_err.update({("nnU-Net", NAMES[r]): T6.loc[r, "old_EF_err"] for r in ["v0", "naive", "replay_w1", "ours_l0.3"]})
        T8["EF_err_old"] = [ef_err.get((nw, m), np.nan) for nw, m in zip(T8.network, T8.method)]
        T8.to_csv(f8, index=False)

    # Table 9: release
    rel = res / "release"
    E5 = pd.read_csv(rel / "release_rules.csv", index_col=0)
    E5v = pd.read_csv(rel / "release_rules_per_vendor.csv")
    E5b = pd.read_csv(rel / "train_then_certify.csv", index_col=0)
    t9a = E5.loc[["dice", "estimate", "default", "certified"],
                 ["violation_pct", "new_EF_err", "ref_acc", "kept_v0_pct"]].rename(
        columns={"violation_pct": "harmful_release_pct", "ref_acc": "vendorD_acc_pct"})
    t9a["vendorD_acc_pct"] *= 100
    t9a.index = t9a.index.map(RULE_NAMES)
    t9b = E5b[["release_rate_pct", "harmful_release_pct", "new_EF_err", "ref_acc"]].rename(
        columns={"ref_acc": "vendorD_acc_pct"})
    t9b["vendorD_acc_pct"] *= 100
    t9b.index = t9b.index.map({"naive": "Naive + certificate", "replay": "Replay + certificate",
                               "ours": "GUARD + certificate"})
    pd.concat({"release_rules": t9a, "train_then_certify": t9b}).to_csv(out / "table9_release.csv")
    key += [f"Release rule {i}: harmful {r.harmful_release_pct:.1f}%" for i, r in t9a.iterrows()]

    # Table S9: every method x vendor x network
    sup = []
    for net, D in (("U-Net", D2), ("nnU-Net", D4)):
        for v in sorted(D.scenario.unique()):
            T = st.summary(D[D.scenario == v], [r for r in D.recipe.unique() if not r.startswith("interp")])
            sup.append(T.assign(network=net, vendor=v))
    pd.concat(sup).reset_index().set_index(["network", "vendor", "recipe"]).to_csv(out / "tableS9_all_methods.csv")

    # Table 10: release report
    summary10, report = release_report(D2)
    report.to_csv(out / "table10_release_report.csv", index=False)
    (out / "table10_release_report.json").write_text(json.dumps(summary10, indent=2, default=float))
    key.append(f"Release report: {summary10}")

    # Table S5: tolerance
    rows = []
    for net, D in (("U-Net", D2), ("nnU-Net", D4)):
        for m, d in (("zone3", 3), ("zone", 5), ("zone7", 7)):
            e, lo, hi, p = st.pooled(D, "ours_l0.3", "replay_w1", m, a.n_boot, rng)
            rows.append(dict(network=net, tolerance=d, guard_minus_replay=ci(e, lo, hi, p)))
    pd.DataFrame(rows).to_csv(out / "tableS5_tolerance.csv", index=False)

    # Table S1: old patients restricted to the 50 ACDC test patients (patient101-patient150)
    def test_only(D):
        num = pd.to_numeric(D.pid.str.extract(r"^patient(\d{3})$")[0], errors="coerce")
        return D[(D.cohort != "old") | (num > 100)]
    rows = []
    for net, D in (("U-Net", D2), ("nnU-Net", D4)):
        Dt = test_only(D)
        for b in ("naive", "replay_w1"):
            row = dict(network=net, comparison=f"GUARD vs {NAMES[b]}", old_patients=Dt[Dt.cohort == "old"].pid.nunique())
            for m in ("harm", "zone", "allacc"):
                e, lo, hi, p = st.pooled(Dt, "ours_l0.3", b, m, a.n_boot, rng)
                row[m] = ci(e, lo, hi, p)
            rows.append(row)
    pd.DataFrame(rows).to_csv(out / "tableS1_acdc_test_only.csv", index=False)

    # Table S8: certificate strictness
    pd.DataFrame([dict(audit_patients=k, max_harmed_certified=max_certifiable_flips(k))
                  for k in (30, 49, 70, 100, 200, 500, 1000)]).to_csv(out / "tableS8_certificate_strictness.csv",
                                                                      index=False)

    # Table S4: penalty weight
    S4 = st.summary(D2, ["replay_w1", "ours_l0.1", "ours_l0.3", "ours_l1"])
    S4[["method", "harm_pct", "outside_zone_pct", "new_EF_err", "all_acc_pct", "old_dice", "new_dice"]].to_csv(
        out / "tableS4_lambda.csv")

    # Table S7: weight interpolation
    curve, matched = st.interpolation_matched(D2, a.n_boot, rng)
    curve.to_csv(out / "tableS7_interpolation_curve.csv", index=False)
    matched.to_csv(out / "tableS7_interpolation_matched.csv", index=False)

    # Table S3: harm by distance to a threshold
    S3 = pd.concat([st.harm_by_distance(D2, ["naive", "pct_l3", "replay_w1", "ours_l0.3"]).assign(network="U-Net"),
                    st.harm_by_distance(D4, ["naive", "replay_w1", "ours_l0.3"]).assign(network="nnU-Net")])
    S3.to_csv(out / "tableS3_harm_by_distance.csv")

    # ------------------------------------------------------------------ figures
    RR = pd.DataFrame(R)
    RR.to_csv(out / "all_differences.csv", index=False)
    F.fig_effects(RR, out)
    counts = st.safe_zone_counts(D2)
    n_qual, n_shown = F.fig_safezone(D2, out, counts)
    F.fig_release(E5, E5v, E5b, out)
    F.fig_tradeoff(T5, T6, curve, matched, out)
    key.append(f"Figure 3: replay out / GUARD in {counts['replay_out_guard_in']}, reverse {counts['guard_out_replay_in']} "
               f"of {counts['n_cases']} cases; {n_shown} of {n_qual} patients shown")
    (out / "key_numbers.txt").write_text("\n".join(key) + "\n", encoding="utf-8")
    print(T5[cols].round(2).to_string())
    print(f"\nSaved every table and figure in {out.resolve()}")


if __name__ == "__main__":
    main()

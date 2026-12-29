"""Statistics on the per-patient results (paper Section 3.9.2).

D is a per-patient table (one row per patient, model, seed and update vendor) as written by
scripts/02_train_and_evaluate.py. Methods are compared with paired differences on the same patients and seeds.

Hierarchical paired bootstrap (pooled over vendors with equal weight):
  * seeds are resampled jointly;
  * old patients and vendor-D patients are resampled jointly across update scenarios (the same people
    appear in every scenario);
  * each vendor's new-site patients are resampled separately.
95% percentile intervals; two-sided p = 2 x the smaller tail share of the bootstrap distribution.
"""
import numpy as np
import pandas as pd

from . import guideline as gl
from .config import DELTA, NAMES

# metric -> (cohorts used, column). "harm" is built from f0 and the update (see harm()).
METRICS = {"harm": (["old"], None), "zone": (["old"], "outside_zone"), "gain": (["new_test"], "EF_err_f"),
           "allacc": (["old", "new_test", "ref"], "ok_any"), "oldacc": (["old"], "ok_any"),
           "zone3": (["old"], "outside_zone_d3"), "zone7": (["old"], "outside_zone_d7")}


def arr(D, recipe, vendor, cohort, col, seeds):
    """seeds x patients matrix of one column, patients sorted by id (paired across methods)."""
    g = D[(D.recipe == recipe) & (D.scenario == vendor) & (D.cohort == cohort) & D.seed.isin(seeds)]
    return g.sort_values(["seed", "pid"])[col].astype(float).values.reshape(len(seeds), -1)


def harm(D, recipe, vendor, seeds, col="ok_any"):
    """h_p (Equation 3): 1 where f0 of the same seed was correct and the update is wrong (old patients).
    col="ok_icd" gives harm on the ICD decision alone."""
    ok0 = arr(D, "v0", vendor, "old", col, seeds)
    return ok0 * (1 - arr(D, recipe, vendor, "old", col, seeds)) if recipe != "v0" else np.zeros_like(ok0)


def fixes(D, recipe, vendor, seeds, col="ok_any"):
    """Positive flips: f0 wrong, the update correct (old patients)."""
    ok0 = arr(D, "v0", vendor, "old", col, seeds)
    return (1 - ok0) * arr(D, recipe, vendor, "old", col, seeds) if recipe != "v0" else np.zeros_like(ok0)


def add_tolerance_columns(D, deltas=(3.0, 7.0)):
    """outside_zone recomputed with another tolerance (evaluation only; training always used DELTA = 5)."""
    ranges = [gl.decision_range(c, i) for c, i in zip(D.cat_gt, D.icd_gt)]
    lo = np.array([a for a, _ in ranges])
    hi = np.array([b for _, b in ranges])
    ef, gt = D.EF.values.astype(float), D.EF_gt.values.astype(float)
    for d in deltas:
        L, H = np.maximum(lo, gt - d), np.minimum(hi, gt + d)
        D[f"outside_zone_d{d:g}"] = ~np.isfinite(ef) | (ef < L) | (ef > H)
    return D


def _two_sided_p(bs):
    return min(1.0, 2 * min((bs >= 0).mean(), (bs <= 0).mean()))


def pooled(D, a, b, metric, n_boot, rng):
    """Difference a - b pooled over vendors -> (estimate, CI low, CI high, p).
    Rates in percentage points; the new-site EF error ("gain") in EF points."""
    vendors = sorted(D.scenario.unique())
    seeds = sorted(set.intersection(*[set(D[(D.scenario == v) & (D.recipe == a)].seed) for v in vendors]))
    cohorts, col = METRICS[metric]
    X = {}
    for v in vendors:
        for c in cohorts:
            X[(v, c)] = (harm(D, a, v, seeds) - harm(D, b, v, seeds) if metric == "harm"
                         else arr(D, a, v, c, col, seeds) - arr(D, b, v, c, col, seeds))
    S = len(seeds)
    n = {c: X[(vendors[0], c)].shape[1] for c in cohorts}

    def stat(si, idx):
        return np.mean([np.concatenate([X[(v, c)][np.ix_(si, idx[(v, c)])] for c in cohorts], 1).mean()
                        for v in vendors])

    full = {(v, c): np.arange(X[(v, c)].shape[1]) for v in vendors for c in cohorts}
    est = stat(np.arange(S), full)
    bs = []
    for _ in range(n_boot):
        shared = {c: rng.integers(0, n[c], n[c]) for c in cohorts if c != "new_test"}
        idx = {(v, c): (rng.integers(0, X[(v, c)].shape[1], X[(v, c)].shape[1]) if c == "new_test" else shared[c])
               for v in vendors for c in cohorts}
        bs.append(stat(rng.integers(0, S, S), idx))
    bs = np.array(bs)
    k = 1.0 if metric == "gain" else 100.0
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return k * est, k * lo, k * hi, _two_sided_p(bs)


def holm(pvalues):
    """Holm-adjusted p-values (Holm, 1979)."""
    p = np.asarray(pvalues, float)
    order, adj, running = np.argsort(p), np.empty(len(p)), 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(p) - i) * p[k]))
        adj[k] = running
    return adj


def summary(D, recipes):
    """Per method: mean over vendors of the per-vendor values (each the mean over seeds)."""
    rows = []
    for r in recipes:
        per_vendor = []
        for v in sorted(D.scenario.unique()):
            seeds = sorted(D[(D.scenario == v) & (D.recipe == r)].seed.unique())
            if not seeds:
                continue
            per_vendor.append(np.vstack([
                harm(D, r, v, seeds).mean(1) * 100,
                arr(D, r, v, "old", "outside_zone", seeds).mean(1) * 100,
                arr(D, r, v, "new_test", "EF_err_f", seeds).mean(1),
                np.concatenate([arr(D, r, v, c, "ok_any", seeds) for c in ("old", "new_test", "ref")], 1).mean(1) * 100,
                arr(D, r, v, "old", "ok_any", seeds).mean(1) * 100,
                arr(D, r, v, "new_test", "ok_any", seeds).mean(1) * 100,
                arr(D, r, v, "ref", "ok_any", seeds).mean(1) * 100,
                harm(D, r, v, seeds, "ok_icd").mean(1) * 100,
                arr(D, r, v, "old", "dice", seeds).mean(1),
                arr(D, r, v, "new_test", "dice", seeds).mean(1),
                fixes(D, r, v, seeds).mean(1) * 100,
                arr(D, r, v, "old", "EF_err_f", seeds).mean(1)]))
        if not per_vendor:
            continue
        M = np.mean(per_vendor, 0)
        rows.append(dict(recipe=r, method=NAMES.get(r, r), harm_pct=M[0].mean(), harm_sd=M[0].std(ddof=1),
                         outside_zone_pct=M[1].mean(), new_EF_err=M[2].mean(), new_EF_err_sd=M[2].std(ddof=1),
                         all_acc_pct=M[3].mean(), old_acc_pct=M[4].mean(), new_acc_pct=M[5].mean(),
                         vendorD_acc_pct=M[6].mean(), icd_harm_pct=M[7].mean(), old_dice=100 * M[8].mean(),
                         new_dice=100 * M[9].mean(), fix_pct=M[10].mean(), old_EF_err=M[11].mean(),
                         ms_per_iter=1000 * D[(D.recipe == r) & (D.cohort == "old")].sec_per_iter.mean()))
    return pd.DataFrame(rows).set_index("recipe")


def seed_variation(D):
    """Harm between two trainings of f0 with different seeds (mean over ordered seed pairs)."""
    v = sorted(D.scenario.unique())[0]
    seeds = sorted(D[(D.scenario == v) & (D.recipe == "v0")].seed.unique())
    ok = arr(D, "v0", v, "old", "ok_any", seeds)
    return 100 * np.mean([(ok[i] * (1 - ok[j])).mean() for i in range(len(seeds)) for j in range(len(seeds)) if i != j])


def interpolation_matched(D, n_boot, rng, ours="ours_l0.3"):
    """Weight interpolation curve (alpha = 0 ... 1) and GUARD compared with the curve at GUARD's own new-site
    EF error, located by linear interpolation and recomputed in every bootstrap resample."""
    alphas = [0.0] + [round(0.1 * k, 1) for k in range(1, 10)] + [1.0]
    curve = ["v0"] + [f"interp_a{a:g}" for a in alphas[1:-1]] + ["naive"]
    vendors = sorted(D.scenario.unique())
    seeds = sorted(set.intersection(*[set(D[(D.scenario == v) & (D.recipe == ours)].seed) for v in vendors]))
    recs = curve + [ours]
    X = {}
    for v in vendors:
        for r in recs:
            X[(v, r, "harm")] = harm(D, r, v, seeds)
            X[(v, r, "zone")] = arr(D, r, v, "old", "outside_zone", seeds)
            X[(v, r, "acc_old")] = arr(D, r, v, "old", "ok_any", seeds)
            X[(v, r, "acc_new")] = arr(D, r, v, "new_test", "ok_any", seeds)
            X[(v, r, "acc_ref")] = arr(D, r, v, "ref", "ok_any", seeds)
            X[(v, r, "gain")] = arr(D, r, v, "new_test", "EF_err_f", seeds)
    S = len(seeds)
    n_old, n_ref = X[(vendors[0], "v0", "harm")].shape[1], X[(vendors[0], "v0", "acc_ref")].shape[1]

    def stats(si, io, ir, inew):
        point = {}
        for r in recs:
            val = {}
            for m in ("harm", "zone", "gain"):
                val[m] = np.mean([X[(v, r, m)][np.ix_(si, inew[v] if m == "gain" else io)].mean() for v in vendors])
            val["allacc"] = np.mean([np.concatenate([X[(v, r, "acc_old")][np.ix_(si, io)],
                                                     X[(v, r, "acc_new")][np.ix_(si, inew[v])],
                                                     X[(v, r, "acc_ref")][np.ix_(si, ir)]], 1).mean() for v in vendors])
            point[r] = val
        g = np.array([point[r]["gain"] for r in curve])
        order = np.argsort(g)
        res = {}
        for m in ("harm", "zone", "allacc"):
            y = np.array([point[r][m] for r in curve])
            matched = np.interp(point[ours]["gain"], g[order], y[order])
            res[m] = (point[ours][m] - matched, matched)
        return point, res

    inew_full = {v: np.arange(X[(v, "v0", "gain")].shape[1]) for v in vendors}
    pts, res = stats(np.arange(S), np.arange(n_old), np.arange(n_ref), inew_full)
    boot = {m: [] for m in ("harm", "zone", "allacc")}
    for _ in range(n_boot):
        si, io, ir = rng.integers(0, S, S), rng.integers(0, n_old, n_old), rng.integers(0, n_ref, n_ref)
        inew = {v: rng.integers(0, len(inew_full[v]), len(inew_full[v])) for v in vendors}
        _, rb = stats(si, io, ir, inew)
        for m in boot:
            boot[m].append(rb[m][0])
    rows = [dict(alpha=a, recipe=r, harm_pct=100 * pts[r]["harm"], outside_zone_pct=100 * pts[r]["zone"],
                 new_EF_err=pts[r]["gain"], all_acc_pct=100 * pts[r]["allacc"]) for a, r in zip(alphas, curve)]
    rows.append(dict(alpha=np.nan, recipe=ours, harm_pct=100 * pts[ours]["harm"],
                     outside_zone_pct=100 * pts[ours]["zone"], new_EF_err=pts[ours]["gain"],
                     all_acc_pct=100 * pts[ours]["allacc"]))
    matched = []
    for m in ("harm", "zone", "allacc"):
        b = np.array(boot[m]) * 100
        lo, hi = np.percentile(b, [2.5, 97.5])
        matched.append(dict(metric=m, GUARD=100 * pts[ours][m], interpolation_at_same_new_error=100 * res[m][1],
                            diff=100 * res[m][0], lo=lo, hi=hi, p=_two_sided_p(b)))
    return pd.DataFrame(rows), pd.DataFrame(matched)


def harm_by_distance(D, recipes, bins=(0, 2.5, 5, 10, 100)):
    """Harm (%) of held-out old patients grouped by the distance of their expert EF to the nearest threshold."""
    old = D[D.cohort == "old"]
    v0 = old[old.recipe == "v0"][["scenario", "seed", "pid", "ok_any", "dist_line_gt"]].rename(columns={"ok_any": "ok0"})
    rows = []
    for r in recipes:
        q = old[old.recipe == r][["scenario", "seed", "pid", "ok_any"]].merge(v0, on=["scenario", "seed", "pid"])
        q["harm"] = q.ok0 & ~q.ok_any
        q["bin"] = pd.cut(q.dist_line_gt, bins=list(bins), right=False)
        for b, g in q.groupby("bin", observed=True):
            label = f"{b.left:g}-{b.right:g}" if b.right < 100 else f">={b.left:g}"
            rows.append(dict(method=NAMES.get(r, r), distance_EF=label, patients=g.pid.nunique(),
                             harm_pct=100 * g.harm.mean()))
    T = pd.DataFrame(rows)
    return T.pivot_table(index="distance_EF", columns="method", values="harm_pct", sort=False).join(
        T.groupby("distance_EF", sort=False).patients.first())


def safe_zone_counts(D):
    """Cases (patient x vendor x seed) where replay left the safe zone and GUARD did not, and the reverse."""
    g = D[(D.cohort == "old") & D.recipe.isin(["replay_w1", "ours_l0.3"])]
    piv = g.pivot_table(index=["scenario", "seed", "pid"], columns="recipe", values="outside_zone", aggfunc="first")
    rep, grd = piv["replay_w1"].astype(bool), piv["ours_l0.3"].astype(bool)
    return dict(replay_out_guard_in=int((rep & ~grd).sum()), guard_out_replay_in=int((grd & ~rep).sum()),
                both_out=int((rep & grd).sum()), n_cases=int(len(piv)))


__all__ = ["arr", "harm", "fixes", "pooled", "holm", "summary", "seed_variation", "interpolation_matched",
           "harm_by_distance", "add_tolerance_columns", "safe_zone_counts", "DELTA"]

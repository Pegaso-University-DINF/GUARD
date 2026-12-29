"""GUARD-release: decision certificate, release rules and release report (paper Sections 3.4 and 3.9.3).

Certificate (Equation 7): with k harmed audit patients among n, release if P(Binomial(n, eps) <= k) <= delta.
With several candidates: order them by EF drift on the training patients B (independent of the audit
patients), test in this order and stop at the first failure (fixed-sequence testing, Learn-then-Test);
release the certified candidate with the lowest new-site validation EF error, or keep f0.
"""
import numpy as np
import pandas as pd
from scipy.stats import binom

from .config import EPS, DELTA_CERT

RULES = ["dice", "default", "estimate", "certified", "oracle"]
RULE_NAMES = {"dice": "Best validation Dice", "estimate": "Observed flip count, no test",
              "default": "Always replay", "certified": "GUARD certificate",
              "oracle": "Oracle (uses test labels; reference only)"}


def binomial_p(k, n, eps=EPS):
    """P(Bin(n, eps) <= k): how likely so few harmed patients are if the true harm rate were eps."""
    return float(binom.cdf(k, n, eps))


def candidate_table(D, seed):
    """Everything a release rule may look at, per candidate model of one vendor and seed.

    flips    harm h_p on each held-out old patient (correct with f0, wrong with the candidate)
    drift    mean |EF - EF_f0| on the old training patients B (used only to order candidates)
    val_*    new-site validation metrics (used to choose among certified candidates)
    test_*   new-site test and vendor-D metrics (used only to evaluate the released model)
    """
    v0_old = D[(D.recipe == "v0") & (D.seed == seed) & (D.cohort == "old")].set_index("pid").sort_index()
    v0_train = D[(D.recipe == "v0") & (D.seed == seed) & (D.cohort == "old_train")].set_index("pid").sort_index()
    C = {}
    for recipe, g in D[D.seed == seed].groupby("recipe"):
        old = g[g.cohort == "old"].set_index("pid").reindex(v0_old.index)
        trn = g[g.cohort == "old_train"].set_index("pid").reindex(v0_train.index)
        flips = v0_old.ok_any.astype(bool).values & ~old.ok_any.fillna(False).astype(bool).values
        drift = np.nanmean(np.abs(trn.EF.values - v0_train.EF.values)) if recipe != "v0" else 0.0
        nv, nt, rf = (g[g.cohort == c] for c in ("new_val", "new_test", "ref"))
        C[recipe] = dict(flips=flips, drift=drift if np.isfinite(drift) else np.inf,
                         val_err=nv.EF_err_f.mean(), val_dice=nv.dice.mean(),
                         test_err=nt.EF_err_f.mean(), test_acc=nt.ok_any.mean(), ref_acc=rf.ok_any.mean(), old=old)
    return C, v0_old


def select(C, rule, audit, eps=EPS, delta=DELTA_CERT, log=None):
    """Which candidate a release rule releases, using only the audit patients (indices `audit`)."""
    names = list(C)
    if rule == "dice":
        return max(names, key=lambda r: C[r]["val_dice"])
    if rule == "default":
        return "replay_w1" if "replay_w1" in C else "v0"
    if rule == "estimate":
        ok = [r for r in names if C[r]["flips"][audit].mean() <= eps]
        return min(ok, key=lambda r: C[r]["val_err"]) if ok else "v0"
    if rule == "certified":
        n, certified = len(audit), []
        # f0 is already deployed (no flips by definition): never tested, always the fallback
        for r in sorted([x for x in names if x != "v0"], key=lambda r: (C[r]["drift"], r)):
            k = int(C[r]["flips"][audit].sum())
            p = binomial_p(k, n, eps)
            if log is not None:
                log.append(dict(candidate=r, drift_EF=C[r]["drift"], flips=k, n=n, p_value=p, certified=p <= delta))
            if p > delta:
                break                                   # fixed-sequence testing stops at the first failure
            certified.append(r)
        return min(certified, key=lambda r: C[r]["val_err"]) if certified else "v0"
    if rule == "oracle":
        ok = [r for r in names if C[r]["flips"].mean() <= eps]
        return min(ok, key=lambda r: C[r]["test_err"]) if ok else "v0"
    raise ValueError(rule)


def max_certifiable_flips(n, eps=EPS, delta=DELTA_CERT):
    """Largest k for which an update with k harmed among n audit patients is still certified (-1: none)."""
    return max([k for k in range(n + 1) if binomial_p(k, n, eps) <= delta], default=-1)


def release_simulation(D, eps=EPS, delta=DELTA_CERT, audit_fraction=0.7, n_splits=200, seed=0):
    """Table 9a / Figure 5A: every release rule on the same candidate pool, over random audit/test splits of
    the 70 held-out old patients. A release is harmful if it harms more than eps of the unseen test patients."""
    rng = np.random.default_rng(seed)
    rows = []
    for vendor, Dv in D.groupby("scenario"):
        for s in sorted(Dv.seed.unique()):
            C, v0_old = candidate_table(Dv, s)
            P = len(v0_old)
            n_audit = int(round(audit_fraction * P))
            for split in range(n_splits):
                perm = rng.permutation(P)
                audit, test = perm[:n_audit], perm[n_audit:]
                for rule in RULES:
                    r = select(C, rule, audit, eps, delta)
                    tf = C[r]["flips"][test].mean()
                    rows.append(dict(vendor=vendor, seed=s, split=split, rule=rule, released=r,
                                     test_flip_pct=100 * tf, violation=tf > eps, kept_v0=(r == "v0"),
                                     new_EF_err=C[r]["test_err"], new_acc=C[r]["test_acc"], ref_acc=C[r]["ref_acc"],
                                     true_flip_pct=100 * C[r]["flips"].mean()))
    return pd.DataFrame(rows)


def summarize_releases(runs, by):
    def tab(g):
        return pd.Series(dict(violation_pct=100 * g.violation.mean(), new_EF_err=g.new_EF_err.mean(),
                              new_acc=g.new_acc.mean(), ref_acc=g.ref_acc.mean(),
                              kept_v0_pct=100 * g.kept_v0.mean()))
    return runs.groupby(by)[list(runs.columns)].apply(tab)


PIPELINES = {"naive": "naive", "replay": "replay_w1", "ours": "ours_l0.3"}


def _pipeline_splits(D, vendor_index, s, audit_fraction, n_splits):
    """Same random splits for every pipeline of one vendor and seed (paired comparison)."""
    C, v0_old = candidate_table(D, s)
    P = len(v0_old)
    n_audit = int(round(audit_fraction * P))
    rng = np.random.default_rng([vendor_index, int(s)])
    return C, v0_old, n_audit, [rng.permutation(P) for _ in range(n_splits)]


def train_then_certify(D, eps=EPS, delta=DELTA_CERT, audit_fraction=0.7, n_splits=200):
    """Table 9b / Figure 5B: train with one method, then certify the full update (release it or keep f0).
    Returns the per-split runs and W[(pipeline, vendor, seed)] = share of splits in which it was released."""
    rows, W = [], {}
    D = D[D.recipe.isin(["v0"] + list(PIPELINES.values()))]
    for vi, vendor in enumerate(sorted(D.scenario.unique())):
        for s in sorted(D.seed.unique()):
            C, _, n_audit, perms = _pipeline_splits(D[(D.scenario == vendor) & (D.seed == s)], vi, s,
                                                    audit_fraction, n_splits)
            for name, recipe in PIPELINES.items():
                released = 0
                for split, perm in enumerate(perms):
                    audit, test = perm[:n_audit], perm[n_audit:]
                    r = select({"v0": C["v0"], recipe: C[recipe]}, "certified", audit, eps, delta)
                    released += r != "v0"
                    tf = C[r]["flips"][test].mean()
                    rows.append(dict(pipeline=name, vendor=vendor, seed=s, split=split, released=r != "v0",
                                     audit_flips=int(C[recipe]["flips"][audit].sum()), violation=tf > eps,
                                     new_EF_err=C[r]["test_err"], new_acc=C[r]["test_acc"], ref_acc=C[r]["ref_acc"]))
                W[(name, vendor, s)] = released / n_splits
    return pd.DataFrame(rows), W


def release_report(D, eps=EPS, delta=DELTA_CERT, audit_fraction=0.7, n_splits=200):
    """Table 10: the first split (vendors and seeds in order, same splits as train_then_certify) in which the
    full GUARD update is certified, with every held-out old patient whose decision changes."""
    for vi, vendor in enumerate(sorted(D.scenario.unique())):
        for s in sorted(D.seed.unique()):
            Ds = D[(D.scenario == vendor) & (D.seed == s) & D.recipe.isin(["v0", "ours_l0.3"])]
            C, v0_old, n_audit, perms = _pipeline_splits(Ds, vi, s, audit_fraction, n_splits)
            for split, perm in enumerate(perms):
                audit = perm[:n_audit]
                k = int(C["ours_l0.3"]["flips"][audit].sum())
                p = binomial_p(k, n_audit, eps)
                if p > delta:
                    continue
                after, in_audit = C["ours_l0.3"]["old"], set(v0_old.index[audit])
                rows = []
                for i, pid in enumerate(v0_old.index):
                    if C["ours_l0.3"]["flips"][i]:
                        rows.append(dict(patient=pid, in_audit_set="yes" if pid in in_audit else "no",
                                         EF_expert=v0_old.loc[pid, "EF_gt"], EF_before=v0_old.loc[pid, "EF"],
                                         EF_after=after.loc[pid, "EF"],
                                         decision_expert=f"{v0_old.loc[pid, 'cat_gt']} / {v0_old.loc[pid, 'icd_gt']}",
                                         decision_before=f"{v0_old.loc[pid, 'cat']} / {v0_old.loc[pid, 'icd']}",
                                         decision_after=f"{after.loc[pid, 'cat']} / {after.loc[pid, 'icd']}"))
                summary = dict(vendor=vendor, seed=int(s), split=split, audit_patients=n_audit, harmed_in_audit=k,
                               p_value=p, certified=True, held_out_old_patients=len(v0_old),
                               decisions_changed=len(rows))
                return summary, pd.DataFrame(rows)
    return None, pd.DataFrame()

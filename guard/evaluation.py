"""Evaluation: one row per patient and model (paper Section 3.9).

Each row holds the predicted and expert EF, both guideline decisions, whether the decision is correct,
mean Dice, the EF error, and whether the EF lies outside the patient's safe zone. All statistics in the paper
are computed from these rows, so every number can be traced back to individual patients.
"""
import numpy as np
import pandas as pd

from . import guideline as gl
from .config import CLASSES, LV
from .training import dice, predict


def _hws(mask):
    """(slices, H, W) -> (H, W, slices)."""
    return np.moveaxis(mask, 0, -1)


def evaluate_patients(model, patients, cohort):
    rows = []
    for p in patients:
        pe = _hws(predict(model, p["ED"][0]))
        ps = _hws(predict(model, p["ES"][0]))
        ge, gs = (_hws(p[ph][1]).astype(np.int16) for ph in ("ED", "ES"))
        ef, ef_gt = gl.ejection_fraction(pe, ps, p["sp"]), gl.ejection_fraction(ge, gs, p["sp"])
        (cat, icd), (cat_gt, icd_gt) = gl.decide(ef), gl.decide(ef_gt)
        mean_dice = np.mean([dice(x == c, y == c) for x, y in ((pe, ge), (ps, gs)) for c in CLASSES])
        rows.append(dict(cohort=cohort, pid=p["pid"], vendor=p.get("vendor", "ACDC"),
                         EF_gt=ef_gt, EF=ef, EF_err=abs(ef - ef_gt) if np.isfinite(ef) else np.nan,
                         dist_line_gt=gl.distance_to_threshold(ef_gt), dice=mean_dice,
                         cat=cat, icd=icd, cat_gt=cat_gt, icd_gt=icd_gt,
                         ok_cat=cat == cat_gt, ok_icd=icd == icd_gt, ok_any=(cat == cat_gt) and (icd == icd_gt)))
    return pd.DataFrame(rows).set_index("pid")


def evaluate_cohorts(model, cohorts):
    """Evaluate one model on every cohort. Adds:
    EF_err_f      EF error, where an undefined EF counts as an error equal to the expert EF
    outside_zone  EF undefined or outside the safe zone
    """
    out = []
    for name, patients in cohorts.items():
        df = evaluate_patients(model, patients, name).reset_index()
        df["EF_undefined"] = ~np.isfinite(df.EF)
        df["EF_err_f"] = df.EF_err.where(np.isfinite(df.EF), df.EF_gt.abs())
        zones = [gl.safe_zone(e, c, i) for e, c, i in zip(df.EF_gt, df.cat_gt, df.icd_gt)]
        df["outside_zone"] = [gl.outside_zone(e, lo, hi) for e, (lo, hi) in zip(df.EF, zones)]
        out.append(df)
    return pd.concat(out, ignore_index=True)


def segmentation_metrics(model, patient):
    """Dice per structure and phase, and predicted / expert LV volumes (Table 8)."""
    pe, ps = predict(model, patient["ED"][0]), predict(model, patient["ES"][0])
    ge, gs = patient["ED"][1].astype(np.int16), patient["ES"][1].astype(np.int16)
    row = {}
    for phase, pr, gt in (("ED", pe, ge), ("ES", ps, gs)):
        for c, name in CLASSES.items():
            row[f"dice_{name}_{phase}"] = dice(pr == c, gt == c)
    sp = patient["sp"]
    row["EDV"], row["ESV"] = gl.volume_ml(_hws(pe), LV, sp), gl.volume_ml(_hws(ps), LV, sp)
    row["EDV_gt"], row["ESV_gt"] = gl.volume_ml(_hws(ge), LV, sp), gl.volume_ml(_hws(gs), LV, sp)
    return row

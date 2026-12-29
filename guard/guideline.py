"""Symbolic layer: ejection fraction, guideline decisions and safe zones (paper Section 3.1-3.2).

These functions are fixed, human-readable rules. They are not learned, and the same functions are used
for training (safe zone, penalty, sampling), evaluation (harm, accuracy) and release (certificate).
"""
import numpy as np

from .config import DELTA, ICD_THR, LV, PRESERVED_THR, REDUCED_THR, TAU


def volume_ml(mask, label, spacing):
    """Volume of one label in mL: number of voxels times voxel volume (Equation 1)."""
    return (mask == label).sum() * spacing[0] * spacing[1] * spacing[2] / 1000.0


def ejection_fraction(mask_ed, mask_es, spacing):
    """EF (%) from the LV volumes at end-diastole and end-systole (Equation 1).

    Returns NaN when no LV is found at end-diastole; such a decision always counts as wrong.
    """
    edv, esv = volume_ml(mask_ed, LV, spacing), volume_ml(mask_es, LV, spacing)
    return 100 * (edv - esv) / edv if edv > 0 else np.nan


def decide(ef):
    """Guideline decision g(e) = (heart-failure category, ICD flag) (Equation 2).

    Category: EF <= 40 reduced (HFrEF), 40 < EF < 50 mildly reduced (HFmrEF), EF >= 50 preserved (HFpEF).
    ICD: EF <= 35. Together these give four decision levels. An undefined EF gives ("NA", "NA").
    """
    if not np.isfinite(ef):
        return "NA", "NA"
    cat = "reduced" if ef <= REDUCED_THR else ("mildly_reduced" if ef < PRESERVED_THR else "preserved")
    return cat, ("ICD" if ef <= ICD_THR else "noICD")


def distance_to_threshold(ef):
    """Distance of an EF value to the nearest guideline threshold (35, 40 or 50)."""
    if not np.isfinite(ef):
        return np.nan
    return min(abs(ef - t) for t in (ICD_THR, REDUCED_THR, PRESERVED_THR))


def decision_range(cat, icd):
    """R(d): the EF interval that produces decision d."""
    if cat == "reduced":
        return (-np.inf, ICD_THR) if icd == "ICD" else (ICD_THR, REDUCED_THR)
    if cat == "mildly_reduced":
        return (REDUCED_THR, PRESERVED_THR)
    return (PRESERVED_THR, np.inf)


def safe_zone(ef_expert, cat_expert, icd_expert, delta=DELTA):
    """Z_p = R(d*_p) intersected with [EF*_p - delta, EF*_p + delta] (Equation 4). Returns (L_p, U_p)."""
    lo, hi = decision_range(cat_expert, icd_expert)
    return max(lo, ef_expert - delta), min(hi, ef_expert + delta)


def outside_zone(ef, lower, upper):
    """True if the EF is undefined or lies outside the safe zone."""
    return (not np.isfinite(ef)) or ef < lower or ef > upper


def risk_weight(ef, lower, upper, tau=TAU):
    """Guideline-risk weight exp(-m_p / tau), with m_p the margin to the nearest safe-zone edge.

    m_p > 0 inside the zone, < 0 outside. An undefined EF gets a fixed high weight.
    """
    if not np.isfinite(ef):
        return float(np.exp(10.0 / tau))
    margin = min(ef - lower, upper - ef)
    return float(np.exp(np.clip(-margin / tau, -20, 20)))

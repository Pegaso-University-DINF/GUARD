"""GUARD: Guideline-grounded Update And Release with Decision certificates.

Modules
  config       fixed settings (guideline thresholds, tolerance, recipes, experiments)
  guideline    symbolic layer: EF, guideline decisions, safe zones
  data         ACDC and M&Ms loading, preprocessing, splits, cohorts
  models       U-Net and nnU-Net architecture
  losses       segmentation loss, safe-zone penalty, straight-through LV volume, PCT
  training     deployed model f0 and every update method
  evaluation   per-patient evaluation
  certificate  release certificate, release rules, release report
  stats        hierarchical bootstrap and summaries
  figures      Figures 2-5 and S1
"""
__version__ = "1.0.0"

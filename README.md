# GUARD: Guideline-Grounded Updating and Certified Release of Cardiac MRI Segmentation Models

GUARD uses an explicit clinical guideline (ESC 2021 heart-failure thresholds on the ejection fraction, EF) twice:

* **GUARD-train**: while a deployed segmentation model is updated with data from a new site, a safe-zone
  penalty keeps the EF of previously seen patients within the range that preserves their guideline decision;
  patients close to a threshold are rehearsed more often.
* **GUARD-release**: before release, an exact binomial test on audit patients certifies that the share of
  patients whose correct decision becomes wrong is below a chosen budget, and a report lists every affected patient.

---

## 1. Installation

Tested with Python 3.10 and PyTorch 2.12 (CUDA 12.6) on one NVIDIA RTX 4090.

```bash
git clone [repository URL]
cd guard-cmr
pip install torch --index-url https://download.pytorch.org/whl/cu126   # PyTorch for your CUDA version
pip install -r requirements.txt
```

## 2. Data

Both datasets are public; please download them from their official pages and accept their terms of use.

| Dataset | Source | Used as |
|---|---|---|
| ACDC (150 patients) | https://www.creatis.insa-lyon.fr/Challenge/acdc/ | original site of the deployed model |
| M&Ms (vendors A-D) | https://www.ub.edu/mnms/ | new sites (A Siemens, B Philips, C GE); D (Canon) never used for training |


## 3. Reproducing the paper

Run the steps in order. Every step can be interrupted and resumed. Outputs go to `work/`.

| Step | Command | What it does | Time (RTX 4090) |
|---|---|---|---|
| 1 | `python scripts/01_prepare_data.py --acdc data/ACDC/database --mnms data/MnM` | preprocess both datasets once, check the splits
| 2 | `python scripts/02_train_and_evaluate.py --exp E2 --acdc data/ACDC/database` | U-Net: deployed models f0 and all update methods, 3 vendors x 5 seeds
|   | `python scripts/02_train_and_evaluate.py --exp E3 --acdc data/ACDC/database` | component analysis (vendor A)
|   | `python scripts/02_train_and_evaluate.py --exp E4 --acdc data/ACDC/database` | nnU-Net architecture 
| 3 | `python scripts/03_segmentation.py --acdc data/ACDC/database` | Dice per structure, LV volumes, Figure 4 
| 4 | `python scripts/04_release.py` | release simulations (CPU) 
| 5 | `python scripts/05_tables_and_figures.py` | every table and figure (CPU)


## 4. Where each result comes from

| Paper | Output in `work/paper/` | Made by |
|---|---|---|
| Table 3 (cohorts) | `table3_cohorts.csv` | step 5 |
| Table 4 (problem) | `table4_problem.csv` | step 5 |
| Table 5 (U-Net) | `table5_unet.csv`, `table5_unet_differences.csv` | step 5 |
| Table 6 (nnU-Net, confirmatory tests) | `table6_nnunet.csv`, `table6_confirmatory.csv` | step 5 |
| Table 7 (components) | `table7_components.csv` | step 5 |
| Table 8 (segmentation) | `table8_segmentation.csv` | steps 3 and 5 |
| Table 9 (release) | `table9_release.csv` | steps 4 and 5 |
| Table 10 (release report) | `table10_release_report.csv` | step 5 |
| Supplementary Tables S1, S3-S5, S7-S9 | `tableS*.csv` | step 5 |
| Supplementary Table S6 | `tableS6_segmentation_per_vendor.csv` | step 3 |
| Figure 1 | `figures/fig1_overview.tex` (TikZ) | LaTeX |
| Figures 2, 3, 5, S1 | `fig2_effects`, `fig3_safezone`, `fig5_release`, `figS1_tradeoff` (.pdf/.png/.tif) | step 5 |
| Figure 4 | `fig4_masks` (.pdf/.png/.tif) | step 3 |
| Numbers quoted in the text | `key_numbers.txt`, `all_differences.csv` | step 5 |

## 5. Where each part of the method is in the code

| Paper | Code |
|---|---|
| EF, Equation 1 | `guard/guideline.py: ejection_fraction` |
| Guideline rules, Equation 2 (four decision levels) | `guard/guideline.py: decide, decision_range` |
| Harm, Equation 3 | `guard/stats.py: harm`; `guard/certificate.py: candidate_table` |
| Safe zone, Equation 4 | `guard/guideline.py: safe_zone` |
| Training loss, Equation 5 | `guard/training.py: train_update` |
| Safe-zone penalty, Equation 6 | `guard/losses.py: safe_zone_penalty` |
| Straight-through EF | `guard/losses.py: lv_volume_straight_through` |
| Guideline-risk rehearsal | `guard/guideline.py: risk_weight`; `guard/training.py: train_update` |
| Frozen batch normalization on old patients | `guard/training.py: frozen_batchnorm` |
| Certificate, Equation 7; fixed-sequence release | `guard/certificate.py: binomial_p, select` |
| Release report | `guard/certificate.py: release_report` |
| Hierarchical bootstrap, Holm correction | `guard/stats.py: pooled, holm` |
| All settings (Supplementary Table S2) | `guard/config.py` |

## 6. Quick test without the datasets

A tiny synthetic dataset with the real folder layout checks that every part of the code runs (CPU, ~10 min):

```bash
python tests/make_synthetic_data.py --out tests/synthetic
python scripts/01_prepare_data.py --acdc tests/synthetic/ACDC/database --mnms tests/synthetic/MnM \
       --work tests/work --splits tests/work/splits.json
python tests/smoke_test.py --work tests/work
```

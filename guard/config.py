"""Fixed settings of the study.

Everything a reader may want to look up is defined here once: the guideline thresholds, the safe-zone
tolerance, the preprocessing grid, the update recipes and the experiments. Symbols follow the paper
(Table 2): DELTA = tolerance of the safe zone, TAU = temperature of guideline-risk sampling, ZONE_CAP = C.
"""
import torch

# --------------------------------------------------------------------------- symbolic layer
# ESC 2021 heart-failure guideline (McDonagh et al., 2021), EF in percent.
ICD_THR = 35.0          # EF <= 35          -> ICD candidate
REDUCED_THR = 40.0      # EF <= 40          -> HFrEF (reduced)
PRESERVED_THR = 50.0    # 40 < EF < 50      -> HFmrEF (mildly reduced); EF >= 50 -> HFpEF (preserved)

DELTA = 5.0             # safe-zone tolerance: CMR scan-to-scan variation of EF (Moody et al., 2015)
TAU = 2.5               # temperature of guideline-risk sampling (EF points)
ZONE_CAP = 4.0          # cap C of the safe-zone penalty (4 x DELTA = 20 EF points)
MIN_EDV_ML = 5.0        # penalty skipped if the predicted end-diastolic LV volume is below this
BAND_PX = 3             # width of the border band that receives the straight-through gradient

# --------------------------------------------------------------------------- data
TARGET_SPACING = 1.25   # mm, in-plane resampling
SIZE = 256              # training crop / pad size in pixels (320 mm field of view)
N_CLASSES = 4           # background, RV, MYO, LV (ACDC label convention)
RV, MYO, LV = 1, 2, 3
CLASSES = {RV: "RV", MYO: "MYO", LV: "LV"}
MNMS_TO_ACDC = {0: 0, 1: 3, 2: 2, 3: 1}    # M&Ms LV=1, MYO=2, RV=3 -> ACDC RV=1, MYO=2, LV=3

UPDATE_VENDORS = ["A", "B", "C"]          # each one is a new site in one update scenario
UNTOUCHED_VENDOR = "D"                    # never used for training or selection
VENDOR_NAMES = {"A": "Siemens", "B": "Philips", "C": "GE", "D": "Canon"}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------------------------------------------------------------- update recipes
# Every recipe runs through the same training loop (guard.training.train_update); they differ only in:
#   replay_w  weight w of the segmentation loss on the rehearsed old patient (0 = no rehearsal)
#   pct       weight of positive-congruent distillation towards f0 (Yan et al., 2021)
#   select    how the old patient is drawn: "uniform", "loss" (segmentation loss) or "risk" (guideline risk)
#   lam       weight lambda of the safe-zone penalty
BASE_RECIPE = dict(replay_w=0.0, pct=0.0, select="uniform", lam=0.0)
RECIPES = {
    "naive": dict(),
    "replay_w0.5": dict(replay_w=0.5),
    "replay_w1": dict(replay_w=1.0),
    "replay_w2": dict(replay_w=2.0),
    "pct_l0.3": dict(pct=0.3),
    "pct_l1": dict(pct=1.0),
    "pct_l3": dict(pct=3.0),
    "ours_l0.1": dict(replay_w=1.0, select="risk", lam=0.1),     # GUARD, lambda = 0.1
    "ours_l0.3": dict(replay_w=1.0, select="risk", lam=0.3),     # GUARD, main setting
    "ours_l1": dict(replay_w=1.0, select="risk", lam=1.0),       # GUARD, lambda = 1
    # component analysis (Table 7)
    "abl_selection_only": dict(replay_w=1.0, select="risk", lam=0.0),
    "abl_penalty_only": dict(replay_w=1.0, select="uniform", lam=0.3),
    "abl_loss_selection": dict(replay_w=1.0, select="loss", lam=0.0),
}

# Readable names used in tables and figures
NAMES = {"v0": "No update (v0)", "naive": "Naive", "pct_l3": "PCT", "replay_w1": "Replay",
         "replay_w2": "Replay (w=2)", "ours_l0.3": "GUARD", "ours_l1": "GUARD (\u03bb=1)",
         "ours_l0.1": "GUARD (\u03bb=0.1)", "abl_loss_selection": "Replay + loss-based sampling",
         "abl_selection_only": "Replay + guideline-risk sampling",
         "abl_penalty_only": "Replay + safe-zone penalty"}

# --------------------------------------------------------------------------- experiments
INTERP_ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
EXPERIMENTS = {
    # main comparison, U-Net: all methods + weight interpolations between f0 and the naive update
    "E2": dict(arch="unet", vendors=UPDATE_VENDORS, seeds=[0, 1, 2, 3, 4],
               recipes=["naive", "replay_w0.5", "replay_w1", "replay_w2", "pct_l0.3", "pct_l1", "pct_l3",
                        "ours_l0.1", "ours_l0.3", "ours_l1"], interp=INTERP_ALPHAS),
    # component analysis, U-Net, vendor A
    "E3": dict(arch="unet", vendors=["A"], seeds=[0, 1, 2, 3, 4],
               recipes=["abl_selection_only", "abl_penalty_only", "abl_loss_selection"], interp=[]),
    # replication with the nnU-Net architecture (confirmatory tests fixed before these runs)
    "E4": dict(arch="nnunet", vendors=UPDATE_VENDORS, seeds=[0, 1, 2, 3, 4],
               recipes=["naive", "replay_w1", "replay_w2", "ours_l0.3", "ours_l1"], interp=[]),
}

# --------------------------------------------------------------------------- training defaults
V0_ITERS, V0_LR = 4000, 1e-3              # deployed model f0
UPDATE_ITERS, UPDATE_LR = 1500, 3e-4      # every update
BATCH = 32                                # new-site slices per iteration
OLD_PATIENTS_PER_ITER = 1                 # rehearsed old patients per iteration (whole ED + ES volumes)
RISK_REFRESH = 100                        # iterations between recomputing the rehearsal probabilities
WARMUP_FRACTION = 0.2                     # lambda rises linearly over the first 20% of iterations

# --------------------------------------------------------------------------- release certificate
EPS = 0.10              # harm budget epsilon
DELTA_CERT = 0.10       # error level delta
AUDIT_FRACTION = 0.7    # 49 of the 70 held-out old patients are audit patients in each simulated split
N_SPLITS = 200          # simulated audit / test splits per vendor and seed

#!/usr/bin/env python3
"""Step 1: preprocess ACDC and M&Ms once and check the patient splits.

Writes  <work>/cache/acdc_preprocessed.pt     all 150 ACDC patients
        <work>/cache/mnms/<patient>.npz         one file per M&Ms patient
Reads   splits/splits.json                      the patient splits used in the paper (created if missing)

Usage:
  python scripts/01_prepare_data.py --acdc "data/ACDC/database" --mnms "data/MnM"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guard.config import UNTOUCHED_VENDOR, UPDATE_VENDORS  # noqa: E402
from guard.data import Data, load_acdc, prepare_mnms  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acdc", required=True, help="ACDC 'database' folder (contains training/ and testing/)")
    ap.add_argument("--mnms", required=True, help="M&Ms root folder (contains the information CSV)")
    ap.add_argument("--work", default="work", help="folder for caches, models and results")
    ap.add_argument("--splits", default="splits/splits.json")
    ap.add_argument("--reorient", action="store_true",
                    help="header-based reorientation of M&Ms (not used in the paper)")
    a = ap.parse_args()
    work = Path(a.work)

    print("ACDC ...")
    load_acdc(a.acdc, work / "cache" / "acdc_preprocessed.pt")
    print("M&Ms ...")
    prepare_mnms(a.mnms, a.acdc, work / "cache" / "mnms", reorient=a.reorient)

    d = Data(a.acdc, work, a.splits)
    print(f"\nACDC: {len(d.old_train)} training patients (f0, rehearsal) | {len(d.val)} validation + "
          f"{len(d.test)} test = {len(d.old)} held-out old patients")
    for v in UPDATE_VENDORS:
        s = d.splits[v]
        print(f"M&Ms vendor {v}: update training {len(s['update_train'])}, validation {len(s['new_val'])}, "
              f"test {len(s['new_test'])}")
    print(f"M&Ms vendor {UNTOUCHED_VENDOR} (untouched): {sum(p['vendor'] == UNTOUCHED_VENDOR for p in d.mnms)}")
    print("\nExpected (paper, Table 3): 80 | 20 + 50 = 70 | A 39/9/47, B 51/12/62, C 31/7/37 | D 50")


if __name__ == "__main__":
    main()

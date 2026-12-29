#!/usr/bin/env python3
"""Tiny synthetic ACDC and M&Ms datasets with the real folder layout, for a quick end-to-end check of the
code on a CPU (tests/smoke_test.sh). The images are simple ellipses, not hearts; the numbers mean nothing.

Usage:  python tests/make_synthetic_data.py --out tests/synthetic
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

GROUPS = ["DCM", "HCM", "MINF", "NOR", "RV"]


def heart(shape, slices, lv_radius, rng):
    """Mask (H, W, S) with LV (3), myocardium (2) and RV (1) as concentric / adjacent ellipses."""
    H, W = shape
    yy, xx = np.mgrid[:H, :W]
    cy, cx = H / 2 + rng.normal(0, 2), W / 2 + rng.normal(0, 2)
    m = np.zeros((H, W, slices), np.int16)
    for z in range(slices):
        r = lv_radius * (1 - 0.15 * abs(z - slices / 2) / slices)
        d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        m[..., z][d < r + 4] = 2
        m[..., z][d < r] = 3
        rv = np.sqrt(((yy - cy) / 1.3) ** 2 + ((xx - cx - r - 10) / 0.8) ** 2) < r * 0.9
        m[..., z][rv & (m[..., z] == 0)] = 1
    return m


def image_from(mask, rng):
    lut = np.array([0.1, 0.6, 0.4, 0.9])
    return (lut[mask] + rng.normal(0, 0.05, mask.shape)).astype(np.float32) * 1000


def save(arr, path, spacing):
    aff = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    img = nib.Nifti1Image(arr, aff)
    img.header.set_zooms(spacing[:arr.ndim])
    nib.save(img, str(path))


def make_acdc(root, rng, per_group_train=5, n_test=5):
    for split, n in (("training", per_group_train * len(GROUPS)), ("testing", n_test)):
        for i in range(n):
            pid = f"patient{(i + 1) if split == 'training' else 100 + i + 1:03d}"
            d = root / split / pid
            d.mkdir(parents=True, exist_ok=True)
            group = GROUPS[i % len(GROUPS)]
            (d / "Info.cfg").write_text(f"ED: 1\nES: 2\nGroup: {group}\nHeight: 170\nNbFrame: 2\nWeight: 70\n")
            r_ed = rng.uniform(14, 18)
            for frame, r in ((1, r_ed), (2, r_ed * rng.uniform(0.6, 0.9))):
                m = heart((96, 96), 6, r, rng)
                save(image_from(m, rng), d / f"{pid}_frame{frame:02d}.nii.gz", (1.5, 1.5, 10.0))
                save(m, d / f"{pid}_frame{frame:02d}_gt.nii.gz", (1.5, 1.5, 10.0))


def make_mnms(root, rng, per_vendor=10):
    root.mkdir(parents=True, exist_ok=True)
    lines = [",External code,VendorName,Vendor,Centre,ED,ES,Age,Pathology,Sex,Height,Weight"]
    k = 0
    for v, name in zip("ABCD", ["Siemens", "Philips", "GE", "Canon"]):
        for i in range(per_vendor):
            pid = f"{v}{i:03d}X"
            d = root / "Training" / "Labeled" / pid
            d.mkdir(parents=True, exist_ok=True)
            r_ed = rng.uniform(14, 18)
            frames = []
            for r in (r_ed, r_ed * rng.uniform(0.6, 0.9), 0):
                frames.append(heart((96, 96), 6, r, rng) if r else np.zeros((96, 96, 6), np.int16))
            # M&Ms labels: LV = 1, MYO = 2, RV = 3 (ACDC uses RV = 1, LV = 3)
            gt = np.stack([np.choose(f, [0, 3, 2, 1]) for f in frames], -1).astype(np.int16)
            img = np.stack([image_from(f, rng) for f in frames], -1)
            save(img, d / f"{pid}_sa.nii.gz", (1.4, 1.4, 9.0, 1.0))
            save(gt, d / f"{pid}_sa_gt.nii.gz", (1.4, 1.4, 9.0, 1.0))
            lines.append(f"{k},{pid},{name},{v},{1 + i % 2},0,1,50,{['NOR', 'HCM'][i % 2]},M,170,70")
            k += 1
    (root / "mnms_info.csv").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/synthetic")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out = Path(a.out)
    make_acdc(out / "ACDC" / "database", rng)
    make_mnms(out / "MnM", rng)
    print(f"Synthetic data written to {out.resolve()}")


if __name__ == "__main__":
    main()

"""Data: ACDC and M&Ms loading, preprocessing, patient splits and cohorts (paper Section 3.5).

Preprocessing (identical for both datasets): intensities clipped to the 1st-99th percentile and
standardized per volume; slices resampled in-plane to 1.25 mm (linear for images, nearest for masks).
ACDC slices are centre-cropped or padded to 256 x 256. M&Ms slices are only padded (to at least 256 and a
multiple of 16), so the whole field of view is evaluated; for training they are centre-fitted to 256.

Each patient is a dict: pid, split, group, sp (voxel spacing in mm), and ED / ES = (images, masks),
both arrays of shape (slices, H, W) in the ACDC label convention (1 RV, 2 MYO, 3 LV).
"""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

from .config import MNMS_TO_ACDC, SIZE, TARGET_SPACING, UNTOUCHED_VENDOR, UPDATE_VENDORS


# ============================================================================ helpers
def center_fit(img, mask):
    """Pad (image with its minimum, mask with 0) and centre-crop one slice to SIZE x SIZE.
    Returns image, mask and the number of foreground pixels lost by the crop."""
    H, W = img.shape
    ph, pw = max(0, SIZE - H), max(0, SIZE - W)
    pad = ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2))
    img = np.pad(img, pad, constant_values=img.min())
    mask = np.pad(mask, pad, constant_values=0)
    H, W = img.shape
    t, l = (H - SIZE) // 2, (W - SIZE) // 2
    before = (mask > 0).sum()
    img, mask = img[t:t + SIZE, l:l + SIZE], mask[t:t + SIZE, l:l + SIZE]
    return img, mask, int(before - (mask > 0).sum())


def normalize(x):
    lo, hi = np.percentile(x, [1, 99])
    x = np.clip(x, lo, hi)
    return (x - x.mean()) / (x.std() + 1e-8)


def fit_slices(patients):
    """Training tensors: every ED and ES slice of the given patients, centre-fitted to SIZE x SIZE."""
    xs, ys = [], []
    for p in patients:
        for phase in ("ED", "ES"):
            X, Y = p[phase]
            for z in range(X.shape[0]):
                x, y, _ = center_fit(X[z].astype(np.float32), Y[z].astype(np.int16))
                xs.append(x)
                ys.append(y)
    return np.stack(xs), np.stack(ys)


# ============================================================================ ACDC
def read_cfg(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def load_acdc_frame(pdir, pid, frame):
    img = nib.load(str(pdir / f"{pid}_frame{frame:02d}.nii.gz"))
    gt = nib.load(str(pdir / f"{pid}_frame{frame:02d}_gt.nii.gz"))
    x = normalize(np.asanyarray(img.dataobj).astype(np.float32))
    y = np.rint(np.asanyarray(gt.dataobj)).astype(np.int16)
    sp = tuple(float(z) for z in img.header.get_zooms()[:3])
    f = (sp[0] / TARGET_SPACING, sp[1] / TARGET_SPACING)
    xs, ys = [], []
    for z in range(x.shape[2]):
        xi = ndi.zoom(x[..., z], f, order=1)
        yi = ndi.zoom(y[..., z], f, order=0)
        xi, yi, _ = center_fit(xi, yi)
        xs.append(xi.astype(np.float32))
        ys.append(yi.astype(np.int16))
    return np.stack(xs), np.stack(ys), (TARGET_SPACING, TARGET_SPACING, sp[2])


def load_acdc(root, cache):
    """All 150 ACDC patients (training + testing folders); cached after the first call."""
    cache = Path(cache)
    if cache.exists():
        return torch.load(cache, weights_only=False)
    data = []
    for split in ("training", "testing"):
        for pdir in sorted((Path(root) / split).glob("patient*")):
            pid = pdir.name
            cfg = read_cfg(pdir / "Info.cfg")
            rec = dict(pid=pid, split=split, group=cfg["Group"], h=float(cfg["Height"]), w=float(cfg["Weight"]))
            for phase, frame in (("ED", int(cfg["ED"])), ("ES", int(cfg["ES"]))):
                x, y, sp = load_acdc_frame(pdir, pid, frame)
                rec[phase], rec["sp"] = (x, y), sp
            data.append(rec)
            print(f"\r  ACDC: {len(data)} patients loaded", end="")
    print()
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, cache)
    return data


def split_train_val(train, seed=0):
    """Fixed split of the 100 ACDC training patients, stratified by diagnostic group: 80 / 20."""
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for g in sorted({p["group"] for p in train}):
        ps = [p for p in train if p["group"] == g]
        idx = rng.permutation(len(ps))
        nv = round(0.2 * len(ps))
        va += [ps[i] for i in idx[:nv]]
        tr += [ps[i] for i in idx[nv:]]
    return tr, va


def per_group_order(tr, per_group, seed):
    """Stratified subset of per_group patients per diagnostic group, in a seed-dependent order.
    With per_group=16 this is all 80 training patients; only their order (and so the slice order seen by the
    random batch sampler) depends on the seed. Kept to reproduce the deployed models of the paper exactly."""
    rng = np.random.default_rng(1000 + seed)
    out = []
    for g in sorted({p["group"] for p in tr}):
        ps = [p for p in tr if p["group"] == g]
        idx = rng.permutation(len(ps))
        out += [ps[i] for i in idx[:per_group]]
    return out


# ============================================================================ M&Ms
def _acdc_orientation(acdc_root):
    f = next(Path(acdc_root).glob("training/patient001/patient001_frame01.nii.gz"))
    img = nib.load(str(f))
    return nib.io_orientation(img.affine)


def _reorient(arr, affine, target, use):
    """Optional header-based reorientation to the ACDC orientation (off in the paper)."""
    if not use:
        return arr, [0, 1, 2], False
    tr = nib.orientations.ornt_transform(nib.io_orientation(affine), target)
    if int(tr[2, 0]) != 2:                    # the slice axis must stay the slice axis
        return arr, [0, 1, 2], False
    out = nib.orientations.apply_orientation(arr, tr)
    perm = [0, 0, 0]
    for i in range(3):
        perm[int(tr[i, 0])] = i
    return out, perm, True


def _prep_mnms_frame(x, y, sp):
    """Same normalization and resampling as ACDC, but pad instead of crop (multiple of 16, >= SIZE)."""
    x = normalize(x)
    f = (sp[0] / TARGET_SPACING, sp[1] / TARGET_SPACING)
    xs, ys = [], []
    for z in range(x.shape[2]):
        xs.append(ndi.zoom(x[..., z], f, order=1).astype(np.float32))
        ys.append(ndi.zoom(y[..., z], f, order=0).astype(np.int16))
    h, w = xs[0].shape
    H, W = max(SIZE, int(np.ceil(h / 16) * 16)), max(SIZE, int(np.ceil(w / 16) * 16))
    pad = (((H - h) // 2, H - h - (H - h) // 2), ((W - w) // 2, W - w - (W - w) // 2))
    X = np.stack([np.pad(a, pad, constant_values=a.min()) for a in xs])
    Y = np.stack([np.pad(b, pad, constant_values=0) for b in ys])
    return X, Y, (TARGET_SPACING, TARGET_SPACING, sp[2])


def prepare_mnms(mnms_root, acdc_root, cache_dir, reorient=False):
    """Read the M&Ms patients once and store one compressed file per patient in cache_dir.

    ED and ES are taken as the two annotated frames (ED = larger LV). Labels are remapped to the ACDC
    convention. Images are stored as float16 and masks as uint8, exactly as in the paper's runs.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    info = pd.read_csv(next(Path(mnms_root).glob("*.csv")))
    target = _acdc_orientation(acdc_root)
    lut = np.array([MNMS_TO_ACDC[i] for i in range(4)])
    gt_files = {f.parent.name: f for f in Path(mnms_root).rglob("*_sa_gt.nii*")}
    skipped = []
    for i in range(len(info)):
        r = info.iloc[i]
        pid = str(info.iloc[i, 1])                       # second column of the M&Ms CSV: external code
        out = cache_dir / f"{pid}.npz"
        if out.exists():
            continue
        gf = gt_files.get(pid)
        if gf is None:
            skipped.append(pid)
            continue
        img = nib.load(str(gf).replace("_sa_gt", "_sa"))
        gt = nib.load(str(gf))
        X4, Y4 = np.asanyarray(img.dataobj), np.rint(np.asanyarray(gt.dataobj)).astype(np.int16)
        zooms = [float(z) for z in img.header.get_zooms()[:3]]
        labelled = [t for t in range(Y4.shape[3]) if Y4[..., t].any()]
        if len(labelled) < 2:
            skipped.append(pid)
            continue
        if len(labelled) > 2:
            labelled = sorted(labelled, key=lambda t: -(Y4[..., t] > 0).sum())[:2]
        lv = {t: (Y4[..., t] == 1).sum() for t in labelled}            # M&Ms label 1 = LV
        frames = {"ED": max(labelled, key=lv.get), "ES": min(labelled, key=lv.get)}
        rec = {}
        for phase, t in frames.items():
            x = X4[..., t].astype(np.float32)
            y = lut[np.clip(Y4[..., t], 0, 3)].astype(np.int16)
            x, perm, _ = _reorient(x, img.affine, target, reorient)
            y, _, _ = _reorient(y, img.affine, target, reorient)
            rec[phase] = _prep_mnms_frame(x, y, [zooms[perm[0]], zooms[perm[1]], zooms[perm[2]]])
        h = float(r.Height) if pd.notna(r.Height) else np.nan
        w = float(r.Weight) if pd.notna(r.Weight) else np.nan
        meta = dict(pid=pid, split="mnms", group=str(r.Pathology), vendor=str(r.Vendor),
                    vendor_name=str(r.VendorName), centre=int(r.Centre), h=h, w=w, sp=list(rec["ED"][2]),
                    folder=gf.parent.parent.name)
        np.savez_compressed(out, ED_x=rec["ED"][0].astype(np.float16), ED_y=rec["ED"][1].astype(np.uint8),
                            ES_x=rec["ES"][0].astype(np.float16), ES_y=rec["ES"][1].astype(np.uint8),
                            meta=json.dumps(meta))
        print(f"\r  M&Ms: {i + 1}/{len(info)} prepared", end="")
    print()
    if skipped:
        print(f"  [warn] skipped (fewer than 2 annotated frames or no mask): {skipped[:10]}")


def load_mnms(cache_dir):
    patients = []
    for f in sorted(Path(cache_dir).glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        p = dict(json.loads(str(z["meta"])))
        p["ED"], p["ES"] = (z["ED_x"], z["ED_y"]), (z["ES_x"], z["ES_y"])
        p["sp"] = tuple(p["sp"])
        patients.append(p)
    return patients


# ============================================================================ splits and cohorts
def _stratified_split(patients, rng, frac):
    """Split patients by stratum (centre, pathology); about frac of each stratum goes to the first part.
    A running remainder keeps the overall fraction exact across strata."""
    strata = {}
    for p in sorted(patients, key=lambda q: q["pid"]):
        strata.setdefault((p.get("centre", 0), p.get("group", "")), []).append(p)
    one, two, carry = [], [], 0.0
    for key in sorted(strata, key=str):
        ps = strata[key]
        idx = rng.permutation(len(ps))
        exact = frac * len(ps) + carry
        k = int(np.floor(exact + 1e-9))
        carry = exact - k
        one += [ps[i] for i in idx[:k]]
        two += [ps[i] for i in idx[k:]]
    return one, two


def make_splits(mnms, path, seed=0):
    """Patient-level splits of each update vendor: 50% test, then the rest 20% validation / 80% update
    training. Stored once in splits.json; if the file exists it is read, never regenerated."""
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text())
    rng = np.random.default_rng(seed)
    splits = {}
    for v in UPDATE_VENDORS:
        test, rest = _stratified_split([p for p in mnms if p["vendor"] == v], rng, 0.5)
        val, train = _stratified_split(rest, rng, 0.2)
        splits[v] = dict(new_test=sorted(p["pid"] for p in test), update_train=sorted(p["pid"] for p in train),
                         new_val=sorted(p["pid"] for p in val))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=1))
    print(f"[splits] created {path}")
    return splits


class Data:
    """All patients of the study, loaded once.

    old_train  80 ACDC training patients: train f0, are rehearsed during updates (B), order release candidates
    old        70 held-out ACDC patients (20 validation + 50 test): harm, safe zone, audit patients
    mnms       all M&Ms patients; the cohorts of one update scenario come from cohorts(vendor)
    """

    def __init__(self, acdc_root, work_dir, splits_file):
        work_dir = Path(work_dir)
        acdc = load_acdc(acdc_root, work_dir / "cache" / "acdc_preprocessed.pt")
        train = [p for p in acdc if p["split"] == "training"]
        self.old_train, self.val = split_train_val(train)
        self.test = [p for p in acdc if p["split"] == "testing"]
        self.old = self.val + self.test
        self.mnms = load_mnms(work_dir / "cache" / "mnms")
        if not self.mnms:
            raise SystemExit("No M&Ms cache found: run scripts/01_prepare_data.py first.")
        self.splits = make_splits(self.mnms, splits_file)
        self._by_id = {p["pid"]: p for p in self.mnms}

    def update_train(self, vendor):
        return [self._by_id[i] for i in self.splits[vendor]["update_train"]]

    def cohorts(self, vendor):
        """Every patient group a model is evaluated on in the scenario 'update with this vendor'."""
        sp = self.splits[vendor]
        return {"old": self.old,
                "new_test": [self._by_id[i] for i in sp["new_test"]],
                "new_val": [self._by_id[i] for i in sp["new_val"]],
                "ref": [p for p in self.mnms if p["vendor"] == UNTOUCHED_VENDOR],
                "old_train": self.old_train}

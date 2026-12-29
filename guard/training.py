"""Training: the deployed model f0 and every update method (paper Sections 3.3 and 3.6).

All update methods share one loop (train_update): the same starting model, the same new-site batches and
the same number of old patients per iteration. Methods differ only in their loss terms (config.RECIPES).
"""
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import guideline as gl
from .config import (BASE_RECIPE, BATCH, CLASSES, DEVICE, MIN_EDV_ML, OLD_PATIENTS_PER_ITER, RECIPES,
                     RISK_REFRESH, UPDATE_ITERS, UPDATE_LR, V0_ITERS, V0_LR, WARMUP_FRACTION)
from .data import fit_slices, per_group_order
from .losses import (autocast, lv_volume_straight_through, pct_loss, safe_zone_penalty, seg_loss_from_logits,
                     segmentation_loss)
from .models import load_model, make_model


# ============================================================================ basic pieces
def augment(x, y):
    """Random rotation (+-15 deg), scaling (+-15%), translation, horizontal flip and intensity change."""
    B, dev = x.shape[0], x.device
    r = lambda: torch.rand(B, device=dev) * 2 - 1           # noqa: E731  uniform in [-1, 1]
    ang, sc = r() * np.pi / 12, 1 + r() * 0.15
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, r() * 0.1], 1),
                         torch.stack([sin, cos, r() * 0.1], 1)], 1)
    flip = torch.rand(B, device=dev) < 0.5
    theta[flip, 0, :] *= -1
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = F.grid_sample(y.unsqueeze(1).float(), grid, mode="nearest", padding_mode="zeros",
                      align_corners=False).squeeze(1).long()
    x = x * (1 + r().view(B, 1, 1, 1) * 0.1) + r().view(B, 1, 1, 1) * 0.1
    return x, y


@torch.no_grad()
def predict(model, volume):
    """Hard segmentation (slices, H, W) of one image volume."""
    model.eval()
    xt = torch.from_numpy(volume.astype(np.float32)).unsqueeze(1).to(DEVICE)
    out = []
    for i in range(0, len(xt), 64):
        with autocast():
            out.append(model(xt[i:i + 64]).argmax(1))
    return torch.cat(out).cpu().numpy().astype(np.int16)


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2 * (a & b).sum() / s


def mean_foreground_dice(model, patients):
    d = []
    for p in patients:
        for phase in ("ED", "ES"):
            x, y = p[phase]
            pr = predict(model, x)
            d += [dice(pr == c, y == c) for c in CLASSES]
    return float(np.mean(d))


def poly_lr(opt, base_lr, it, iters):
    for g in opt.param_groups:
        g["lr"] = base_lr * (1 - (it - 1) / iters) ** 0.9


def to_tensors(patients):
    X, Y = fit_slices(patients)
    return torch.from_numpy(X).unsqueeze(1).to(DEVICE), torch.from_numpy(Y).long().to(DEVICE)


# ============================================================================ deployed model f0
def train_deployed(arch, train_patients, val_patients, seed, iters=V0_ITERS, lr=V0_LR, batch=BATCH):
    """f0: AdamW, polynomial learning-rate decay, checkpoint with the best validation Dice
    (evaluated 16 times during training, i.e. every 250 of 4000 iterations)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    X, Y = to_tensors(per_group_order(train_patients, 16, seed))
    model = make_model(arch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, t0 = -1.0, None, time.time()
    eval_every = max(50, iters // 16)
    for it in range(1, iters + 1):
        model.train()
        poly_lr(opt, lr, it, iters)
        idx = torch.randint(len(X), (batch,), device=DEVICE)
        xb, yb = augment(X[idx], Y[idx])
        loss = segmentation_loss(model, xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it % eval_every == 0 or it == iters:
            vd = mean_foreground_dice(model, val_patients)
            if vd > best:
                best, best_state = vd, copy.deepcopy(model.state_dict())
            print(f"\r    f0 {arch} seed {seed}: it {it}/{iters}  val Dice {vd:.4f}  best {best:.4f}"
                  f"  ({time.time() - t0:.0f}s)", end="")
    print()
    return best_state


def get_deployed(arch, seed, data, models_dir, iters=V0_ITERS, batch=BATCH):
    """Load f0 from models_dir/<arch>/v0_s<seed>.pt, or train and store it."""
    f = Path(models_dir) / arch / f"v0_s{seed}.pt"
    if f.exists():
        return torch.load(f, map_location=DEVICE)
    print(f"[f0] training {arch}, seed {seed}")
    sd = train_deployed(arch, data.old_train, data.val, seed, iters=iters, batch=batch)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sd, f)
    return sd


# ============================================================================ old patients
class frozen_batchnorm:
    """Context manager: batch-normalization layers use their running statistics and do not update them.
    Forward passes on old patients run inside it, so the statistics come from new-site batches only, the same
    way for every method. (Instance normalization, used by the nnU-Net architecture, is not affected.)"""

    def __init__(self, model):
        self.bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]

    def __enter__(self):
        for m in self.bns:
            m.eval()

    def __exit__(self, *exc):
        for m in self.bns:
            m.train()


def old_patient_bank(deployed, old_train):
    """The rehearsed old patients B: whole ED/ES volumes, expert masks and the safe zone (L_p, U_p)."""
    from .evaluation import evaluate_patients
    ev = evaluate_patients(deployed, old_train, "old_train")
    bank = []
    for p in old_train:
        r = ev.loc[p["pid"]]
        lower, upper = gl.safe_zone(r.EF_gt, r.cat_gt, r.icd_gt)
        sp = p["sp"]
        bank.append(dict(pid=p["pid"], L=lower, H=upper, sp=sp, voxel_ml=sp[0] * sp[1] * sp[2] / 1000.0,
                         xED=torch.from_numpy(p["ED"][0].astype(np.float32)).unsqueeze(1),
                         xES=torch.from_numpy(p["ES"][0].astype(np.float32)).unsqueeze(1),
                         yED=torch.from_numpy(p["ED"][1].astype(np.int64)),
                         yES=torch.from_numpy(p["ES"][1].astype(np.int64))))
    return bank


@torch.no_grad()
def current_ef(model, bank):
    """Current EF of every bank patient (used to refresh guideline-risk sampling)."""
    out = []
    for p in bank:
        pe = np.moveaxis(predict(model, p["xED"].squeeze(1).numpy()), 0, -1)
        ps = np.moveaxis(predict(model, p["xES"].squeeze(1).numpy()), 0, -1)
        out.append(gl.ejection_fraction(pe, ps, p["sp"]))
    model.train()
    return np.array(out)


@torch.no_grad()
def current_seg_loss(model, bank):
    """Current segmentation loss of every bank patient (used by loss-based sampling)."""
    model.eval()
    out = []
    for p in bank:
        total = 0.0
        for phase in ("ED", "ES"):
            with autocast():
                logits = model(p[f"x{phase}"].to(DEVICE))
            total += seg_loss_from_logits(logits, p[f"y{phase}"].to(DEVICE)).item()
        out.append(total / 2)
    model.train()
    return np.array(out)


# ============================================================================ one update
def train_update(recipe, arch, v0_state, seed, new_data, bank, iters=UPDATE_ITERS, lr=UPDATE_LR, batch=BATCH,
                 old_per_iter=OLD_PATIENTS_PER_ITER, refresh=RISK_REFRESH):
    """Update f0 with new-site data using one recipe. Returns (state dict, seconds per iteration).

    Loss per iteration (Equation 5):  L = L_seg(new) + (1/|P|) sum_p [ w L_seg(p) + pct KL(p) + lambda rho(t) V_p ]
    with rho(t) the linear warm-up over the first 20% of iterations.
    """
    r = dict(BASE_RECIPE, **RECIPES[recipe])
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = load_model(arch, v0_state)
    teacher = None
    if r["pct"] > 0:
        teacher = load_model(arch, v0_state).eval()
        for q in teacher.parameters():
            q.requires_grad_(False)
    uses_old = r["replay_w"] > 0 or r["pct"] > 0 or r["lam"] > 0
    Xn, Yn = new_data
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(10_000 + seed)
    N = len(bank)
    probs = np.full(N, 1.0 / N)
    t0, log, n_log = time.time(), {}, 0
    for it in range(1, iters + 1):
        # guideline-risk (or loss-based) rehearsal: 50% uniform + 50% proportional to the risk weight
        if uses_old and r["select"] != "uniform" and (it == 1 or it % refresh == 0):
            if r["select"] == "loss":
                risk = current_seg_loss(model, bank)
            else:
                efs = current_ef(model, bank)
                risk = np.array([gl.risk_weight(e, p["L"], p["H"]) for e, p in zip(efs, bank)])
            probs = 0.5 / N + 0.5 * (risk / risk.sum() if risk.sum() > 0 else np.full(N, 1.0 / N))
        model.train()
        poly_lr(opt, lr, it, iters)
        warmup = min(1.0, it / (WARMUP_FRACTION * iters))
        idx = torch.randint(len(Xn), (batch,), device=DEVICE)
        xb, yb = augment(Xn[idx], Yn[idx])
        loss = segmentation_loss(model, xb, yb)                       # learn the new site
        terms = {"seg_new": loss.item()}
        if uses_old:
            extra = loss.new_zeros(())
            patients = [bank[int(i)] for i in rng.choice(N, size=old_per_iter, p=probs)]
            for p in patients:
                xs = {ph: p[f"x{ph}"].to(DEVICE) for ph in ("ED", "ES")}
                ys = {ph: p[f"y{ph}"].to(DEVICE) for ph in ("ED", "ES")}
                with frozen_batchnorm(model), autocast():
                    logits = {ph: model(xs[ph]) for ph in ("ED", "ES")}
                if r["replay_w"] > 0:                                  # rehearse the old patient
                    rep = sum(seg_loss_from_logits(logits[ph], ys[ph]) for ph in ("ED", "ES")) / 2
                    extra = extra + r["replay_w"] * rep
                    terms["replay"] = terms.get("replay", 0) + rep.item() / len(patients)
                if r["pct"] > 0:                                       # positive-congruent distillation
                    for ph in ("ED", "ES"):
                        with torch.no_grad(), autocast():
                            t_logits = teacher(xs[ph])
                        kl = pct_loss(logits[ph], t_logits, ys[ph])
                        extra = extra + r["pct"] * kl / 2
                        terms["pct"] = terms.get("pct", 0) + kl.item() / (2 * len(patients))
                if r["lam"] > 0:                                       # keep its decision (safe zone)
                    edv = lv_volume_straight_through(logits["ED"], p["voxel_ml"])
                    esv = lv_volume_straight_through(logits["ES"], p["voxel_ml"])
                    if edv.item() < MIN_EDV_ML:        # (almost) empty LV: EF meaningless, penalty skipped
                        terms["zone_skipped"] = terms.get("zone_skipped", 0) + 1.0 / len(patients)
                        continue
                    ef = 100 * (edv - esv) / edv
                    v = safe_zone_penalty(ef, p["L"], p["H"])
                    extra = extra + r["lam"] * warmup * v
                    terms["zone"] = terms.get("zone", 0) + v.item() / len(patients)
            loss = loss + extra / len(patients)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        for k, v in terms.items():
            log[k] = log.get(k, 0) + v
        n_log += 1
        if it % max(1, iters // 10) == 0 or it == iters:
            print(f"\r    {recipe:20s} it {it:5d}/{iters}  " + "  ".join(f"{k} {v / n_log:.3f}" for k, v in log.items())
                  + f"  ({time.time() - t0:.0f}s)", end="")
            log, n_log = {}, 0
    print()
    return copy.deepcopy(model.state_dict()), (time.time() - t0) / iters


def interpolate(state0, state1, alpha):
    """Weight interpolation (1 - alpha) * f0 + alpha * naive (Wortsman et al., 2022; Schumann et al., 2024)."""
    return {k: ((state0[k].float() * (1 - alpha) + state1[k].float() * alpha).to(state0[k].dtype)
                if state0[k].is_floating_point() else state1[k].clone()) for k in state0}

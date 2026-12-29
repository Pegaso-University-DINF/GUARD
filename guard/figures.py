"""Figures 2-5 and Supplementary Figure S1 (Frontiers format: 180 mm wide, 8 pt text, PDF + PNG + TIF)."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from . import guideline as gl  # noqa: E402
from .config import DELTA, ICD_THR, NAMES, PRESERVED_THR, REDUCED_THR  # noqa: E402

MM = 1 / 25.4
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#ececec", "#bdbdbd"
NET_COL = {"U-Net": "#257de0", "nnU-Net": "#6a4ce2"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
METRIC_LABEL = {"harm": "Harmful decision flips\n(old patients, % points)",
                "zone": "Outside safe zone\n(old patients, % points)",
                "allacc": "Correct decisions\n(all patients, % points)",
                "gain": "New-site EF error\n(EF points)"}
BETTER = {"harm": "lower", "zone": "lower", "allacc": "higher", "gain": "lower"}


def _style(ax, grid_axis="both"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c8c8c8")
    ax.tick_params(colors=INK2, length=3)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def _panel(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, va="bottom", ha="right")


def save(fig, out, name):
    """PDF (for LaTeX), PNG (preview) and TIF (Frontiers upload: RGB, 300 dpi, LZW)."""
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    try:
        from PIL import Image
        Image.open(out / f"{name}.png").convert("RGB").save(out / f"{name}.tif", dpi=(300, 300),
                                                            compression="tiff_lzw")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] TIF export of {name} failed: {e}")


# ============================================================================ Figure 2
def fig_effects(R, out):
    """Forest plot: GUARD minus comparator per metric (columns) and comparison x network (rows)."""
    metrics = ["harm", "zone", "allacc", "gain"]
    rows = [("U-Net", "naive"), ("U-Net", "pct_l3"), ("U-Net", "replay_w1"), ("nnU-Net", "naive"),
            ("nnU-Net", "replay_w1")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(180 * MM, 62 * MM), sharey=True)
    ypos = {r: i for i, r in enumerate(reversed(rows))}
    for j, (ax, m) in enumerate(zip(axes, metrics)):
        _style(ax, grid_axis="x")
        ax.axvline(0, color=INK, lw=0.8)
        for (net, comp), y in ypos.items():
            q = R[(R.network == net) & (R.a == "ours_l0.3") & (R.b == comp) & (R.metric == m)]
            if q.empty:
                continue
            q = q.iloc[0]
            sig, c = q.lo > 0 or q.hi < 0, NET_COL[net]
            ax.plot([q.lo, q.hi], [y, y], color=c, lw=1.6, solid_capstyle="round")
            ax.plot(q.est, y, "o", ms=5.5, mfc=c if sig else "white", mec=c, mew=1.5, zorder=3)
            if q.confirmatory:
                ax.annotate("\u2020", (q.hi, y), xytext=(4, -1), textcoords="offset points", fontsize=9, color=INK,
                            va="center")
        lo, hi = ax.get_xlim()
        span = max(abs(lo), abs(hi)) * 1.15
        ax.set_xlim(-span, span)
        ax.set_xlabel(METRIC_LABEL[m] + ("\n\u2190 favours GUARD" if BETTER[m] == "lower" else "\nfavours GUARD \u2192"),
                      color=INK2)
        ax.axhline(1.5, color="#d9d9d9", lw=0.8, ls=":")
        _panel(ax, "(" + "ABCD"[j] + ")", x=0.0)
        ax.set_ylim(-0.6, len(rows) - 0.4)
    axes[0].set_yticks(list(ypos.values()), [f"GUARD vs {NAMES[c]}" for (_, c) in ypos])
    for (net, _), y in ypos.items():
        axes[0].get_yticklabels()[y].set_color(NET_COL[net])
    handles = [Line2D([], [], color=NET_COL["U-Net"], marker="o", lw=1.6, label="U-Net"),
               Line2D([], [], color=NET_COL["nnU-Net"], marker="o", lw=1.6, label="nnU-Net"),
               Line2D([], [], color=INK2, marker="o", mfc=INK2, lw=0, label="95% CI excludes 0"),
               Line2D([], [], color=INK2, marker="o", mfc="white", lw=0, label="95% CI includes 0"),
               Line2D([], [], color=INK, marker="$\u2020$", lw=0, ms=7, label="confirmatory test")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout(w_pad=1.2)
    fig.text(0.99, 1.0, "Each point: GUARD minus the comparator, with 95% CI", ha="right", va="bottom",
             fontsize=8, color=INK2)
    save(fig, out, "fig2_effects")


# ============================================================================ Figure 3
def fig_safezone(D, out, counts, vendor="A", seed=0, n_max=8):
    """Old patients whose EF left the safe zone with replay but not with GUARD (U-Net, vendor A, seed 0;
    at most n_max, evenly spaced by expert EF). Returns the number of qualifying patients and shown."""
    g = D[(D.cohort == "old") & D.recipe.isin(["v0", "replay_w1", "ours_l0.3"])]
    piv = g.pivot_table(index=["scenario", "seed", "pid"], columns="recipe", values=["EF", "outside_zone"],
                        aggfunc="first")
    piv.columns = [f"{v}|{r}" for v, r in piv.columns]
    rep_out, grd_out = piv["outside_zone|replay_w1"].astype(bool), piv["outside_zone|ours_l0.3"].astype(bool)
    ref = g[g.recipe == "v0"].set_index(["scenario", "seed", "pid"])[["EF_gt", "cat_gt", "icd_gt"]]
    sel = piv[rep_out & ~grd_out].join(ref).xs((vendor, seed), level=("scenario", "seed")).sort_values("EF_gt")
    n_qualifying = len(sel)
    if not n_qualifying:
        return 0, 0
    sel = sel.iloc[np.linspace(0, len(sel) - 1, min(n_max, len(sel))).round().astype(int)]
    vals = np.concatenate([sel[c].values.astype(float) for c in ("EF_gt", "EF|v0", "EF|replay_w1", "EF|ours_l0.3")])
    vals = vals[np.isfinite(vals)]
    lo_x, hi_x = min(30, vals.min()) - 4, max(55, vals.max()) + 4
    fig, ax = plt.subplots(figsize=(120 * MM, (14 + 7.5 * len(sel)) * MM))
    _style(ax, grid_axis=None)
    for t in (ICD_THR, REDUCED_THR, PRESERVED_THR):
        ax.axvline(t, color="#d9d9d9", lw=0.8, zorder=0)
        ax.text(t, len(sel) - 0.35, f"{t:g}", ha="center", fontsize=8, color=INK2)
    for i, (pid, r) in enumerate(sel.iterrows()):
        a, b = gl.decision_range(r.cat_gt, r.icd_gt)
        L, H = max(a, r.EF_gt - DELTA, lo_x), min(b, r.EF_gt + DELTA, hi_x)
        ax.add_patch(plt.Rectangle((L, i - 0.3), H - L, 0.6, color="#00b894", alpha=0.16, lw=0, zorder=1))
        for x, m, c, lab in ((r["EF|v0"], "o", "#8a8a8a", "v0 (before update)"), (r["EF|replay_w1"], "s", "#257de0", "Replay"),
                             (r["EF|ours_l0.3"], "D", "#00b894", "GUARD"), (r.EF_gt, "x", INK, "Expert")):
            if np.isfinite(x):
                ax.scatter(x, i, marker=m, s=26 if m == "x" else 22, color=c, edgecolor="white" if m != "x" else None,
                           lw=0.8, zorder=3, label=lab if i == 0 else None)
    ax.set_yticks(range(len(sel)), list(sel.index), color=INK)
    ax.set_xlim(lo_x, hi_x)
    ax.set_ylim(-0.7, len(sel) + 0.4)
    ax.set_xlabel("Left-ventricular ejection fraction (%)", color=INK2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False, handletextpad=0.3)
    ax.text(1.0, -0.42, f"All vendors and seeds: Replay out / GUARD in = {counts['replay_out_guard_in']} cases;  "
            f"GUARD out / Replay in = {counts['guard_out_replay_in']} cases", transform=ax.transAxes, ha="right",
            fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, out, "fig3_safezone")
    return n_qualifying, len(sel)


# ============================================================================ Figure 4
def fig_masks(patient, masks, efs, out):
    """Expert, f0, replay and GUARD contours of one patient, mid-ventricular slice, ED and ES.
    masks: {label: (ED mask, ES mask)} as (slices, H, W); efs: {label: EF}."""
    gt_ed, gt_es = masks["Expert"]
    both = np.where(((gt_ed == 3).sum((1, 2)) > 0) & ((gt_es == 3).sum((1, 2)) > 0))[0]
    z = int(both[len(both) // 2]) if len(both) else int(np.argmax((gt_ed == 3).sum((1, 2))))
    ys, xs = np.where((gt_ed[z] > 0) | (gt_es[z] > 0))
    cy, cx, h = int(ys.mean()), int(xs.mean()), 48
    crop = (slice(max(cy - h, 0), cy + h), slice(max(cx - h, 0), cx + h))
    colours = {2: "#f2a600", 1: "#257de0", 3: "#e8384f"}            # LV drawn last so it stays visible
    short = {"reduced": "HFrEF", "mildly_reduced": "HFmrEF", "preserved": "HFpEF"}
    fig, axes = plt.subplots(2, len(masks), figsize=(180 * MM, 105 * MM))
    for j, label in enumerate(masks):
        for i, (phase, k) in enumerate((("ED", 0), ("ES", 1))):
            ax = axes[i, j]
            ax.imshow(patient[phase][0][z][crop], cmap="gray", interpolation="nearest")
            m = masks[label][k][z][crop]
            for c, col in colours.items():
                if (m == c).any():
                    ax.contour((m == c).astype(float), levels=[0.5], colors=[col], linewidths=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_visible(False)
            if i == 0:
                cat, icd = gl.decide(efs[label])
                verdict = "reference" if label == "Expert" else (
                    "correct" if gl.decide(efs[label]) == gl.decide(efs["Expert"]) else "decision changed")
                ax.set_title(f"{label}\nEF {efs[label]:.1f}%, {short.get(cat, cat)}{', ICD' if icd == 'ICD' else ''}"
                             f"\n{verdict}", fontsize=8, color=INK)
            if j == 0:
                ax.set_ylabel(phase, fontsize=8, color=INK)
    fig.legend(handles=[Line2D([], [], color=colours[3], lw=2, label="LV"),
                        Line2D([], [], color=colours[2], lw=2, label="MYO"),
                        Line2D([], [], color=colours[1], lw=2, label="RV")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out, "fig4_masks")
    return z


# ============================================================================ Figure 5
def fig_release(rules, rules_per_vendor, pipelines, out, delta=0.10):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(180 * MM, 60 * MM), gridspec_kw=dict(width_ratios=[1.25, 1]))
    order = [r for r in ["dice", "estimate", "default", "certified"] if r in rules.index]
    lab = {"dice": "Best validation Dice", "estimate": "Flip count, no statistics", "default": "Always replay",
           "certified": "GUARD release certificate"}
    _style(a1, grid_axis="x")
    y = np.arange(len(order))[::-1]
    a1.barh(y, rules.loc[order, "violation_pct"].values, height=0.55,
            color=["#00b894" if r == "certified" else NEUTRAL for r in order], zorder=2)
    for yi, r in zip(y, order):
        pv = rules_per_vendor[rules_per_vendor.rule == r]
        a1.scatter(pv.violation_pct, np.full(len(pv), yi), s=14, color="white", edgecolor=INK, lw=0.8, zorder=3)
    a1.axvline(100 * delta, color=INK, lw=0.9, ls="--", zorder=1)
    a1.text(100 * delta + 0.6, y.min() - 0.62, f"target \u2264 {100 * delta:.0f}%", color=INK, fontsize=8)
    a1.set_ylim(y.min() - 0.85, y.max() + 0.5)
    a1.set_yticks(y, [f"{lab[r]}  ({rules.loc[r, 'violation_pct']:.1f}%)" for r in order], color=INK)
    a1.set_xlabel("Releases harming >10% of unseen old patients (%)\nbar: all vendors; dots: vendors A, B, C",
                  color=INK2)
    _panel(a1, "(A)")
    _style(a2, grid_axis="y")
    names = [p for p in ["naive", "replay", "ours"] if p in pipelines.index]
    xb = np.arange(len(names))
    rr = pipelines.loc[names, "release_rate_pct"].values
    a2.bar(xb, rr, width=0.55, color=NEUTRAL, zorder=2)
    for xi, p in zip(xb, names):
        a2.text(xi, pipelines.loc[p, "release_rate_pct"] + 1.5, f"{pipelines.loc[p, 'release_rate_pct']:.0f}%",
                ha="center", color=INK, fontsize=8)
    pretty = {"naive": "Naive", "replay": "Replay", "ours": "GUARD"}
    a2.set_xticks(xb, [f"{pretty[p]}\nerror {pipelines.loc[p, 'new_EF_err']:.2f}" for p in names])
    a2.set_xlabel("new-site EF error after the release decision (EF points)", color=INK2)
    a2.set_ylim(0, max(rr) * 1.3 + 5)
    a2.set_xlim(-0.75, len(names) - 0.25)
    a2.set_ylabel("Updates passing the certificate (%)", color=INK2)
    _panel(a2, "(B)")
    fig.tight_layout(w_pad=2)
    save(fig, out, "fig5_release")


# ============================================================================ Supplementary Figure S1
def fig_tradeoff(unet, nnunet, curve, matched, out):
    """Harm to old patients (x) against new-site EF error (y) per method; lower left is better.
    (A) U-Net with the weight-interpolation curve, (B) the crowded U-Net region enlarged, (C) nnU-Net."""
    BLUE, ORANGE, AQUA, GRAY, DGRAY = "#257de0", "#f47230", "#00a07f", "#8a8a8a", "#4a4a4a"
    style = {"v0": (GRAY, "o", True), "naive": (ORANGE, "o", True), "pct_l3": (DGRAY, "s", True),
             "replay_w1": (BLUE, "o", True), "replay_w2": (BLUE, "o", False), "ours_l0.3": (AQUA, "o", True),
             "ours_l1": (AQUA, "o", False)}
    label = {"v0": "No update ($f_0$)", "naive": "Naive", "pct_l3": "PCT", "replay_w1": "Replay",
             "replay_w2": "Replay ($w$=2)", "ours_l0.3": "GUARD", "ours_l1": "GUARD ($\\lambda$=1)"}
    cur = curve[curve.recipe.str.startswith(("v0", "interp", "naive"))].sort_values("alpha")
    m_harm = float(matched.set_index("metric").loc["harm", "interpolation_at_same_new_error"])
    m_err = float(unet.loc["ours_l0.3", "new_EF_err"])

    def point(ax, T, r, text=None, dx=0, dy=0, ha="left"):
        c, mk, filled = style[r]
        x, y = T.loc[r, "harm_pct"], T.loc[r, "new_EF_err"]
        ax.scatter(x, y, s=34, marker=mk, facecolor=c if filled else "white", edgecolor=c, linewidth=1.4, zorder=5)
        if text is not False:
            ax.annotate(text or label[r], (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                        color=INK, fontsize=8, zorder=6)

    def draw_curve(ax, alpha_labels, offsets):
        ax.plot(cur.harm_pct, cur.new_EF_err, color=GRAY, lw=1.2, zorder=2)
        mid = cur[cur.recipe.str.startswith("interp")]
        ax.scatter(mid.harm_pct, mid.new_EF_err, s=9, color=GRAY, zorder=3)
        for _, r in mid.iterrows():
            if round(r.alpha, 1) in alpha_labels:
                dx, dy = offsets[round(r.alpha, 1)]
                ax.annotate(f"$\\alpha$={r.alpha:.1f}", (r.harm_pct, r.new_EF_err), xytext=(dx, dy),
                            textcoords="offset points", fontsize=8, color=INK2, zorder=4)

    def frame(ax, title, xlim, ylim, xt):
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks(xt)
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("Harmful flips, old patients (%)")
        ax.set_title(title, fontsize=8, color=INK, loc="left", pad=4)

    fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 68 * MM), gridspec_kw=dict(wspace=0.45))
    ax = axs[0]
    draw_curve(ax, (0.1,), {0.1: (5, 2)})
    for r in ("replay_w1", "replay_w2", "ours_l0.3", "ours_l1"):
        point(ax, unet, r, text=False)
    point(ax, unet, "v0", dx=6, dy=2)
    point(ax, unet, "naive", dy=10, ha="center")
    if "pct_l3" in unet.index:
        point(ax, unet, "pct_l3", dy=10, ha="center")
    x0, x1, y0, y1 = 2.6, 5.4, 4.58, 4.95
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK2, lw=0.8, ls="--", zorder=1))
    ax.annotate("enlarged in (B)", (x0, y1), xytext=(0, 3), textcoords="offset points", fontsize=8, color=INK2,
                ha="left", va="bottom")
    frame(ax, "(A)  U-Net", (-0.5, 10.5), (4.05, 6.1), [0, 2, 4, 6, 8, 10])
    ax.set_ylabel("New-site EF error (EF points)")
    ax.text(0.97, 0.80, "better: lower left", transform=ax.transAxes, fontsize=8, color=INK2, ha="right", va="top")

    ax = axs[1]
    draw_curve(ax, (0.4, 0.5), {0.4: (6, 0), 0.5: (6, -9)})
    ax.scatter(m_harm, m_err, s=36, marker="D", facecolor="white", edgecolor=GRAY, lw=1.4, zorder=5)
    ax.annotate("interpolation at\nGUARD's error", (m_harm, m_err), xytext=(4.45, 4.648), textcoords="data",
                fontsize=8, color=INK2, ha="left", va="top", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    point(ax, unet, "ours_l0.3", dx=7, dy=-1)
    point(ax, unet, "ours_l1", dx=7)
    point(ax, unet, "replay_w2", dy=-10, ha="center")
    point(ax, unet, "replay_w1", dy=-10, ha="center")
    frame(ax, "(B)  U-Net, enlarged", (x0, x1), (y0, y1), [3, 4, 5])

    ax = axs[2]
    point(ax, nnunet, "v0", dx=6, dy=2)
    point(ax, nnunet, "naive", dy=-10, ha="center")
    point(ax, nnunet, "replay_w1", dx=6, dy=-7)
    point(ax, nnunet, "replay_w2", dx=6, dy=4)
    point(ax, nnunet, "ours_l0.3", dx=-6, dy=-8, ha="right")
    point(ax, nnunet, "ours_l1", dx=5, dy=5)
    frame(ax, "(C)  nnU-Net architecture", (-0.5, 11.5), (4.2, 5.75), [0, 2, 4, 6, 8, 10])
    ax.text(0.97, 0.97, "better: lower left", transform=ax.transAxes, fontsize=8, color=INK2, ha="right", va="top")
    fig.subplots_adjust(left=0.07, right=0.975, top=0.91, bottom=0.17)
    save(fig, out, "figS1_tradeoff")

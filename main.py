import argparse
import os
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

import one
import two
import three

warnings.filterwarnings("ignore")

ONE_CSV   = "CVE_Dataset_-_one.csv"
TWO_CSV   = "CVE_Dataset_-_two.csv"
THREE_CSV = "CVE_Dataset_-_three.csv"

PALETTE = {
    "blue":   "#2D6BE4",
    "orange": "#F5820D",
    "red":    "#E42D2D",
    "green":  "#2DBD6E",
    "purple": "#8A3FFC",
    "grey":   "#9CA3AF",
    "bg":     "#F8FAFC",
    "panel":  "#FFFFFF",
    "text":   "#1E293B",
    "muted":  "#64748B",
}


# ── shared style helper ───────────────────────────────────────────────────────

def _style(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PALETTE["panel"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CBD5E1")
    ax.tick_params(colors=PALETTE["muted"], labelsize=7)
    ax.xaxis.label.set_color(PALETTE["muted"])
    ax.yaxis.label.set_color(PALETTE["muted"])
    if title:
        ax.set_title(title, fontsize=9, fontweight="bold",
                     color=PALETTE["text"], pad=6)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=7)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7)


# ════════════════════════════════════════════════════════════════════════════
# MODULE 1 — Apriori plots
# ════════════════════════════════════════════════════════════════════════════

def plot_apriori_bars(ax, rules):
    """Top rules by confidence — horizontal bar chart."""
    if not rules:
        ax.text(0.5, 0.5, "No rules found", ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color=PALETTE["muted"])
        _style(ax, "Apriori — Top Rules by Confidence")
        return
    labels = [f"{r['vendor']} → {r['vuln']}" for r in rules]
    conf   = [r["confidence"] for r in rules]
    colors = plt.cm.Blues(np.linspace(0.4, 0.85, len(labels)))
    bars = ax.barh(labels, conf, color=colors, edgecolor="white", lw=0.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    _style(ax, "Module 1 — Apriori: Top Vendor → Vulnerability Rules",
           "Confidence", "")
    for bar, rule in zip(bars, rules):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"lift {rule['lift']:.2f}", va="center", fontsize=6,
                color=PALETTE["muted"])


def plot_apriori_scatter(ax, rules):
    """Support vs confidence scatter coloured by lift."""
    if not rules:
        ax.text(0.5, 0.5, "No rules found", ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color=PALETTE["muted"])
        _style(ax, "Apriori — Support vs Confidence")
        return
    sup  = [r["support"]    for r in rules]
    conf = [r["confidence"] for r in rules]
    lift = [r["lift"]       for r in rules]
    sc = ax.scatter(sup, conf, c=lift, cmap="plasma", s=40, alpha=0.8,
                    edgecolors="white", linewidths=0.3)
    plt.colorbar(sc, ax=ax, label="Lift", pad=0.02).ax.tick_params(labelsize=6)
    _style(ax, "Apriori — Support vs Confidence (colour = Lift)",
           "Support", "Confidence")


def plot_apriori_vendor_counts(ax, rules):
    """How many rules each vendor appears in."""
    if not rules:
        ax.text(0.5, 0.5, "No rules found", ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color=PALETTE["muted"])
        _style(ax, "Apriori — Rules per Vendor")
        return
    from collections import Counter
    counts = Counter(r["vendor"] for r in rules)
    vendors = list(counts.keys())
    vals    = [counts[v] for v in vendors]
    order   = np.argsort(vals)
    ax.barh([vendors[i] for i in order], [vals[i] for i in order],
            color=PALETTE["blue"], alpha=0.75)
    _style(ax, "Apriori — Rule Count per Vendor", "# Rules", "")


# ════════════════════════════════════════════════════════════════════════════
# MODULE 2 — Bayesian Gamma / Patch time plots
# ════════════════════════════════════════════════════════════════════════════

def plot_patch_bars(ax, estimates):
    """Posterior mean patch days + 95 % CI per vuln type."""
    if not estimates:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color=PALETTE["muted"])
        _style(ax, "Bayesian Gamma — Patch Time per Vuln Type")
        return
    labels = [v for v, _ in estimates]
    means  = [r["posterior_mean"]               for _, r in estimates]
    lows   = [r["posterior_mean"] - r["ci_low"]  for _, r in estimates]
    highs  = [r["ci_high"] - r["posterior_mean"] for _, r in estimates]
    colors = plt.cm.Oranges(np.linspace(0.4, 0.85, len(labels)))
    ax.barh(labels, means, xerr=[lows, highs], color=colors,
            capsize=3, edgecolor="white", lw=0.4,
            error_kw={"elinewidth": 1, "ecolor": "#aaaaaa"})
    ax.invert_yaxis()
    _style(ax, "Module 2 — Bayesian Gamma: Patch Time by Vulnerability Type",
           "Posterior mean patch days", "")
    for i, (_, r) in enumerate(estimates):
        ax.text(r["ci_high"] + 0.4, i, f"n={r['n']}", va="center",
                fontsize=6, color=PALETTE["muted"])


def plot_patch_gamma_pdf(ax, estimates):
    """Overlay Gamma PDFs for each vuln type."""
    if not estimates:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color=PALETTE["muted"])
        _style(ax, "Gamma Posterior PDFs")
        return
    x = np.linspace(0, 90, 400)
    cmap = plt.cm.tab10
    for idx, (vtype, r) in enumerate(estimates):
        mean = r["posterior_mean"]
        std  = (r["ci_high"] - r["ci_low"]) / (2 * 1.96)
        if std <= 0 or mean <= 0:
            continue
        alpha = mean**2 / std**2
        scale = std**2 / mean
        pdf   = stats.gamma.pdf(x, a=alpha, scale=scale)
        ax.plot(x, pdf, lw=1.4, label=vtype[:20],
                color=cmap(idx / len(estimates)), alpha=0.85)
    ax.set_xlim(0, 90)
    _style(ax, "Module 2 — Gamma Posterior PDFs per Vuln Type",
           "Days to Patch", "Density")
    ax.legend(fontsize=5.5, frameon=False, ncol=2)


def plot_patch_mae(ax, estimates):
    """MAE bar chart for types that have CV metrics."""
    data = [(v, r["mae"]) for v, r in estimates if r.get("mae") is not None]
    if not data:
        ax.text(0.5, 0.5, "No CV metrics\n(need n ≥ 10 per type)",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=8, color=PALETTE["muted"])
        _style(ax, "Gamma CV — MAE per Vuln Type")
        return
    labels, maes = zip(*data)
    order = np.argsort(maes)
    ax.barh([labels[i] for i in order], [maes[i] for i in order],
            color=PALETTE["orange"], alpha=0.78)
    _style(ax, "Module 2 — Gamma CV: MAE per Vulnerability Type",
           "MAE (days)", "")


# ════════════════════════════════════════════════════════════════════════════
# MODULE 3 — Bayesian Beta / Zero-day plots
# ════════════════════════════════════════════════════════════════════════════

def plot_zeroday_bars(ax, estimates):
    """Posterior P(zero-day) + 95 % CI per vuln type."""
    if not estimates:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color=PALETTE["muted"])
        _style(ax, "Beta — Zero-Day Prevalence")
        return
    labels = [v for v, _ in estimates]
    probs  = [r["p_zero_day"]                for _, r in estimates]
    lows   = [r["p_zero_day"] - r["ci_low"]  for _, r in estimates]
    highs  = [r["ci_high"] - r["p_zero_day"] for _, r in estimates]
    colors = plt.cm.Reds(np.linspace(0.38, 0.85, len(labels)))
    ax.barh(labels, probs, xerr=[lows, highs], color=colors,
            capsize=3, edgecolor="white", lw=0.4,
            error_kw={"elinewidth": 1, "ecolor": "#aaaaaa"})
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    _style(ax, "Module 3 — Bayesian Beta: Zero-Day Prevalence by Vulnerability",
           "Posterior P(zero-day)", "")
    for i, (_, r) in enumerate(estimates):
        ax.text(min(r["ci_high"] + 0.01, 0.97), i,
                f"n={r['n']}", va="center", fontsize=6, color=PALETTE["muted"])


def plot_zeroday_beta_pdf(ax, estimates):
    """Overlay Beta posterior PDFs for each vuln type."""
    if not estimates:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color=PALETTE["muted"])
        _style(ax, "Beta Posterior PDFs")
        return
    x = np.linspace(0.001, 0.999, 500)
    cmap = plt.cm.tab10
    for idx, (vtype, r) in enumerate(estimates):
        p  = r["p_zero_day"]
        ci = r["ci_high"] - r["ci_low"]
        if ci <= 0:
            continue
        # Recover approximate Beta params from mean and CI width
        var    = (ci / (2 * 1.96)) ** 2
        denom  = max(var, 1e-9)
        alpha  = p * ((p * (1 - p) / denom) - 1)
        beta_p = (1 - p) * ((p * (1 - p) / denom) - 1)
        if alpha <= 0 or beta_p <= 0:
            continue
        pdf = stats.beta.pdf(x, alpha, beta_p)
        ax.plot(x, pdf, lw=1.4, label=vtype[:20],
                color=cmap(idx / len(estimates)), alpha=0.85)
    ax.set_xlim(0, 1)
    _style(ax, "Module 3 — Beta Posterior PDFs per Vuln Type",
           "P(zero-day)", "Density")
    ax.legend(fontsize=5.5, frameon=False, ncol=2)


def plot_zeroday_counts(ax, estimates):
    """Stacked bar: zero-day vs non-zero-day counts per vuln type."""
    if not estimates:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color=PALETTE["muted"])
        _style(ax, "Zero-Day vs Non-Zero-Day Counts")
        return
    labels = [v for v, _ in estimates]
    zd     = [r["n_zeroday"]          for _, r in estimates]
    non_zd = [r["n"] - r["n_zeroday"] for _, r in estimates]
    y = np.arange(len(labels))
    ax.barh(y, zd,     color=PALETTE["red"],    alpha=0.8, label="Zero-day")
    ax.barh(y, non_zd, left=zd, color=PALETTE["grey"], alpha=0.5, label="Non-zero-day")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    _style(ax, "Module 3 — Zero-Day vs Non-Zero-Day Counts", "Count", "")
    ax.legend(fontsize=6.5, frameon=False)


# ════════════════════════════════════════════════════════════════════════════
# Summary panel
# ════════════════════════════════════════════════════════════════════════════

def plot_summary(ax, rules, patch_estimates, zd_estimates, overall_rate):
    ax.axis("off")
    ax.set_facecolor(PALETTE["bg"])

    top_rule    = rules[0] if rules else {}
    slowest_vt  = patch_estimates[0]  if patch_estimates  else ("—", {})
    riskiest_vt = zd_estimates[0]     if zd_estimates     else ("—", {})

    lines = [
        ("MODULE 1 — Apriori",                    PALETTE["blue"]),
        (f"  Rules generated : {len(rules)}",      PALETTE["text"]),
        (f"  Top rule        : {top_rule.get('vendor','—')} → {top_rule.get('vuln','—')}",
         PALETTE["text"]),
        (f"  Confidence      : {top_rule.get('confidence', 0):.3f}",  PALETTE["text"]),
        (f"  Lift            : {top_rule.get('lift', 0):.3f}",        PALETTE["text"]),
        ("", PALETTE["text"]),
        ("MODULE 2 — Bayesian Gamma (Patch Time)", PALETTE["orange"]),
        (f"  Slowest to patch: {slowest_vt[0]}",   PALETTE["text"]),
        (f"  Posterior mean  : {slowest_vt[1].get('posterior_mean','—')} days",
         PALETTE["text"]),
        (f"  95% CI          : ({slowest_vt[1].get('ci_low','—')}, "
         f"{slowest_vt[1].get('ci_high','—')})",   PALETTE["text"]),
        ("", PALETTE["text"]),
        ("MODULE 3 — Bayesian Beta (Zero-Day)",    PALETTE["red"]),
        (f"  Overall ZD rate : {overall_rate:.1%}", PALETTE["text"]),
        (f"  Riskiest type   : {riskiest_vt[0]}",  PALETTE["text"]),
        (f"  P(zero-day)     : {riskiest_vt[1].get('p_zero_day', 0):.3f}",
         PALETTE["text"]),
        (f"  95% CI          : ({riskiest_vt[1].get('ci_low','—')}, "
         f"{riskiest_vt[1].get('ci_high','—')})",  PALETTE["text"]),
    ]

    y = 0.97
    for text, color in lines:
        bold = text and not text.startswith(" ")
        ax.text(0.05, y, text, transform=ax.transAxes, fontsize=8,
                color=color, fontweight="bold" if bold else "normal", va="top")
        y -= 0.052

    ax.set_title("Summary", fontsize=9, fontweight="bold",
                 color=PALETTE["text"], pad=6)


# ════════════════════════════════════════════════════════════════════════════
# Assemble dashboard
# ════════════════════════════════════════════════════════════════════════════

def build_dashboard(rules, patch_estimates, zd_estimates, overall_rate,
                    output_path="cve_dashboard.png"):

    fig = plt.figure(figsize=(22, 18), facecolor=PALETTE["bg"])
    fig.suptitle(
        "CISA CVE-KEV 2025 — Multi-Module Analysis Dashboard",
        fontsize=15, fontweight="bold", color=PALETTE["text"], y=0.98,
    )

    gs = gridspec.GridSpec(
        4, 3, figure=fig,
        hspace=0.55, wspace=0.38,
        top=0.94, bottom=0.04, left=0.08, right=0.97,
    )

    # Row 0 — Module 1 (Apriori)
    ax_ab  = fig.add_subplot(gs[0, 0])   # confidence bars
    ax_as  = fig.add_subplot(gs[0, 1])   # support vs confidence scatter
    ax_avc = fig.add_subplot(gs[0, 2])   # rules per vendor

    # Row 1 — Module 2 (Patch time)
    ax_pb  = fig.add_subplot(gs[1, 0])   # patch bars
    ax_pg  = fig.add_subplot(gs[1, 1])   # Gamma PDFs
    ax_pm  = fig.add_subplot(gs[1, 2])   # MAE

    # Row 2 — Module 3 (Zero-day)
    ax_zb  = fig.add_subplot(gs[2, 0])   # ZD bars
    ax_zp  = fig.add_subplot(gs[2, 1])   # Beta PDFs
    ax_zc  = fig.add_subplot(gs[2, 2])   # stacked counts

    # Row 3 — Summary
    ax_sum = fig.add_subplot(gs[3, :])

    # ── draw ──
    plot_apriori_bars(ax_ab, rules)
    plot_apriori_scatter(ax_as, rules)
    plot_apriori_vendor_counts(ax_avc, rules)

    plot_patch_bars(ax_pb, patch_estimates)
    plot_patch_gamma_pdf(ax_pg, patch_estimates)
    plot_patch_mae(ax_pm, patch_estimates)

    plot_zeroday_bars(ax_zb, zd_estimates)
    plot_zeroday_beta_pdf(ax_zp, zd_estimates)
    plot_zeroday_counts(ax_zc, zd_estimates)

    plot_summary(ax_sum, rules, patch_estimates, zd_estimates, overall_rate)

    # Row section labels
    for label, y_frac, color in [
        ("① Apriori",      0.953, PALETTE["blue"]),
        ("② Patch Time",   0.710, PALETTE["orange"]),
        ("③ Zero-Day",     0.467, PALETTE["red"]),
        ("④ Summary",      0.210, PALETTE["purple"]),
    ]:
        fig.text(0.005, y_frac, label, fontsize=8, fontweight="bold",
                 color=color, rotation=90, va="center")

    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=PALETTE["bg"])
    print(f"[main.py] Dashboard saved → {output_path}")


# ════════════════════════════════════════════════════════════════════════════
# Entry point
# ════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir",    default=".")
    parser.add_argument("--output",      default="cve_dashboard.png")
    parser.add_argument("--min-support", type=float, default=0.05)
    args = parser.parse_args()

    one_csv   = os.path.join(args.data_dir, ONE_CSV)
    two_csv   = os.path.join(args.data_dir, TWO_CSV)
    three_csv = os.path.join(args.data_dir, THREE_CSV)

    for p in [one_csv, two_csv, three_csv]:
        if not os.path.exists(p):
            print(f"[main.py] ERROR — file not found: {p}")
            sys.exit(1)

    print("=" * 60)
    print("  CISA CVE-KEV 2025 — Multi-Module Analysis")
    print("=" * 60)

    print("\n── MODULE 1 ── Apriori ──")
    rules = one.run(one_csv, min_support=args.min_support)

    print("\n── MODULE 2 ── Bayesian Patch Time ──")
    patch_estimates = two.run(two_csv)

    print("\n── MODULE 3 ── Bayesian Zero-Day ──")
    zero_day_estimates, overall_rate = three.run(three_csv)
    print(f"\n[main.py] Overall 2025 zero-day rate: {overall_rate:.1%}")

    print("\n── DASHBOARD ── Building figure …")
    build_dashboard(rules, patch_estimates, zero_day_estimates, overall_rate,
                    output_path=args.output)
    print("[main.py] Done.")


if __name__ == "__main__":
    main()
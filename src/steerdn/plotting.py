"""Figures: Pareto fronts, effective-alpha diagnostics, interference plots."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .evaluate import pareto_front  # noqa: E402
from .utils import ensure_dir  # noqa: E402

COLORS = {
    "raw": "#8b5cf6",
    "norm": "#f59e0b",
    "ablate_add": "#64748b",
    "denoise_naive": "#ef4444",
    "denoise_ocd": "#16a34a",
    "denoise_ocd_norm": "#0ea5e9",
    "clean": "#111827",
}


# tagged variants (e.g. "denoise_ocd[lmc]") get their own shade of the family colour
_FAMILY_SHADES = {
    "denoise_ocd": ["#16a34a", "#0ea5e9", "#0d9488", "#65a30d", "#0369a1"],
    "denoise_naive": ["#ef4444", "#f97316", "#be123c", "#c2410c", "#9f1239"],
}
_assigned: Dict[str, str] = {}


def _color(name: str) -> str:
    """Stable colours: fixed for baselines, one shade per tagged denoiser variant."""
    if name in _assigned:
        return _assigned[name]
    for fam, shades in _FAMILY_SHADES.items():
        if name.startswith(fam):
            used = sum(1 for k in _assigned if k.startswith(fam))
            _assigned[name] = shades[used % len(shades)]
            return _assigned[name]
    for k, c in COLORS.items():
        if name.startswith(k):
            _assigned[name] = c
            return c
    _assigned[name] = "#334155"
    return _assigned[name]


def plot_pareto(
    rows: Sequence[Dict],
    path: str | Path,
    x: str = "fluency",
    y: str = "concept_lexical_score",
    title: str = "",
    annotate_alpha: bool = True,
    front_only: bool = False,
) -> None:
    ensure_dir(Path(path).parent)
    fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=150)
    methods = sorted({r["method"] for r in rows if r["method"] != "clean"})
    for m in methods:
        pts = [r for r in rows if r["method"] == m]
        pts = pareto_front(pts, x, y) if front_only else sorted(pts, key=lambda r: r["alpha"])
        pts = sorted(pts, key=lambda r: r[x])
        ax.plot([p[x] for p in pts], [p[y] for p in pts], "-o", ms=5, lw=2,
                color=_color(m), label=m)
        if annotate_alpha:
            for p in pts:
                ax.annotate(f"{p['alpha']:g}", (p[x], p[y]), fontsize=6,
                            textcoords="offset points", xytext=(3, 4), color=_color(m))
    clean = [r for r in rows if r["method"] == "clean"]
    if clean:
        ax.scatter([clean[0][x]], [clean[0][y]], marker="*", s=160, color="#111827",
                   zorder=5, label="no steering")
    ax.set_xlabel({"fluency": "Fluency score ↑"}.get(x, x))
    ax.set_ylabel({"concept_lexical_score": "Concept score ↑"}.get(y, y))
    ax.set_title(title or "Steering trade-off")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_curve(
    rows: Sequence[Dict],
    path: str | Path,
    x: str = "alpha",
    y: str = "ppl",
    title: str = "",
    logy: bool = False,
) -> None:
    ensure_dir(Path(path).parent)
    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=150)
    for m in sorted({r["method"] for r in rows}):
        pts = sorted([r for r in rows if r["method"] == m and y in r], key=lambda r: r[x])
        if not pts:
            continue
        ax.plot([p[x] for p in pts], [p[y] for p in pts], "-o", ms=4, color=_color(m), label=m)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title or f"{y} vs {x}")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_effective_alpha(geo_rows: Sequence[Dict], path: str | Path, title: str = "") -> None:
    """Requested alpha vs the component along v that actually survives."""
    ensure_dir(Path(path).parent)
    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=150)
    for m in sorted({r["method"] for r in geo_rows}):
        pts = sorted([r for r in geo_rows if r["method"] == m], key=lambda r: r["requested_alpha"])
        ax.plot([p["requested_alpha"] for p in pts], [p["effective_alpha"] for p in pts],
                "-o", ms=4, color=_color(m), label=m)
    lim = max([r["requested_alpha"] for r in geo_rows] + [1.0])
    ax.plot([0, lim], [0, lim], "--", color="#94a3b8", lw=1, label="identity")
    ax.set_xlabel("requested α (units of E‖h‖)")
    ax.set_ylabel("effective α along v")
    ax.set_title(title or "Does the method secretly rescale α?")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_interference(rows: Sequence[Dict], path: str | Path, title: str = "") -> None:
    ensure_dir(Path(path).parent)
    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=150)
    for m in sorted({r["method"] for r in rows}):
        pts = sorted([r for r in rows if r["method"] == m], key=lambda r: r["alpha"])
        ax.plot([p["alpha"] for p in pts], [p["n_features_newly_active"] for p in pts],
                "-o", ms=4, color=_color(m), label=m)
    ax.set_xlabel("α")
    ax.set_ylabel("# unrelated SAE features switched on")
    ax.set_title(title or "Collateral feature activation")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

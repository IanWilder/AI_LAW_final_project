# src/geoloc_eval/visualization.py

from __future__ import annotations

"""
Visualization utilities for the geolocation evaluation pipeline.

This module is intentionally separate from experiment orchestration so that
notebooks and scripts can use it without accidentally triggering API calls.
"""

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from matplotlib.colors import ListedColormap

from .scoring import SCORE_LABELS


# -----------------------------------------------------------------------------
# 0. Shared helpers
# -----------------------------------------------------------------------------


def normalize_image_key(name: str) -> str:
    """Lowercased stem only (no path, no extension)."""
    return Path(name).stem.lower()


def load_results(
    patterns: Iterable[str],
) -> pd.DataFrame:
    """
    Load and concatenate result CSVs into a single DataFrame.

    Parameters
    ----------
    patterns:
        Glob patterns for result CSVs, e.g.
          ["results/geolocation_results_*.csv",
           "results/geolocation_single_image_results_*.csv"].

    Returns
    -------
    pandas.DataFrame
        Concatenated results with a numeric 'score' column. Rows without a
        parseable score are dropped.
    """
    dfs: List[pd.DataFrame] = []
    for pattern in patterns:
        for path in Path(".").glob(pattern):
            dfs.append(pd.read_csv(path))

    if not dfs:
        raise FileNotFoundError("No result CSVs found for given patterns.")

    df = pd.concat(dfs, ignore_index=True)
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df.dropna(subset=["score"])

    return df


# Bellingcat-style palette (copied from scoring)
SCORE_COLORS = [
    "#d95f0e",  # 0
    "#fe9929",  # 1
    "#fed98e",  # 2
    "#fee6ce",  # 3
    "#f7fcb9",  # 4
    "#d9f0a3",  # 5
    "#addd8e",  # 6
    "#78c679",  # 7
    "#41ab5d",  # 8
    "#238443",  # 9
    "#005a32",  # 10
]
SCORE_CMAP = ListedColormap(SCORE_COLORS)


CONDITION_DISPLAY = {
    "baseline": "Baseline",
    "test1_feature_extraction": "Feature extraction",
    "test2_hypothesis_generation": "Hypothesis generation",
    "test3_verification": "Verification",
}


# -----------------------------------------------------------------------------
# 1. Global heatmaps (model × condition)
# -----------------------------------------------------------------------------


def plot_model_condition_heatmap(
    df: pd.DataFrame,
    scale: str = "absolute",
    out_path: Optional[Path] = None,
) -> None:
    """
    Plot a heatmap of average score by (model_display, condition).

    WHY:
        This is the core "who is good at this task and how does prompting
        change things?" view. It abstracts away per-image noise and surfaces
        stable patterns.

    Parameters
    ----------
    df:
        Results DataFrame with at least:
          - model_display
          - condition
          - score
    scale:
        "absolute" -> color scale is fixed at [0, 10].
        "zoom"     -> min/max based on data range.
    out_path:
        If provided, the figure is saved to this path (PNG). Otherwise it is
        shown inline.
    """
    df = df.copy()
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df.dropna(subset=["score"])

    df_agg = (
        df.groupby(["model_display", "condition"], as_index=False)["score"]
        .mean()
    )

    df_agg["condition_display"] = df_agg["condition"].map(
        lambda c: CONDITION_DISPLAY.get(c, c),
    )

    mat = df_agg.pivot(
        index="model_display",
        columns="condition_display",
        values="score",
    )

    # Sort models by baseline if present.
    if "Baseline" in mat.columns:
        mat = mat.loc[mat["Baseline"].sort_values(ascending=False).index]

    if scale == "absolute":
        vmin, vmax = 0.0, 10.0
        cbar_label = "Average geolocation score (0–10)"
    elif scale == "zoom":
        vmin = float(mat.min().min())
        vmax = float(mat.max().max())
        if vmin == vmax:
            vmin -= 0.1
            vmax += 0.1
        cbar_label = f"Average geolocation score ({vmin:.1f}–{vmax:.1f})"
    else:
        raise ValueError("scale must be 'absolute' or 'zoom'")

    fig, ax = plt.subplots(
        figsize=(
            max(8, 0.6 * len(mat.columns)),
            max(4, 0.5 * len(mat.index)),
        ),
    )
    sns = __import__("seaborn").seaborn  # lazy import to avoid hard dependency at import time
    sns.heatmap(
        data=mat,
        ax=ax,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        vmin=vmin,
        vmax=vmax,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": cbar_label},
    )
    ax.set_title("Average geolocation score by model and prompting condition")
    ax.set_xlabel("Prompting condition")
    ax.set_ylabel("Model")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    plt.tight_layout()

    if out_path is not None:
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    else:
        plt.show()


def plot_condition_delta_heatmap(
    df: pd.DataFrame,
    baseline_condition: str = "baseline",
    out_path: Optional[Path] = None,
) -> None:
    """
    Plot (condition - baseline) average score per model.

    WHY:
        Raw scores hide the question "does prompting actually help this
        model?". This view surfaces relative gains/losses for each
        condition per model.
    """
    df = df.copy()
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df.dropna(subset=["score"])

    base = (
        df[df["condition"] == baseline_condition]
        .groupby("model_display")["score"]
        .mean()
    )

    df_agg = (
        df.groupby(["model_display", "condition"], as_index=False)["score"]
        .mean()
    )
    df_agg["condition_display"] = df_agg["condition"].map(
        lambda c: CONDITION_DISPLAY.get(c, c),
    )

    mat = df_agg.pivot(
        index="model_display",
        columns="condition_display",
        values="score",
    )
    mat = mat.sub(base, axis=0)

    if "Baseline" in mat.columns:
        mat = mat.drop(columns=["Baseline"])
        mat = mat.loc[base.sort_values(ascending=False).index]

    vmin = float(mat.min().min())
    vmax = float(mat.max().max())
    limit = max(abs(vmin), abs(vmax))
    vmin, vmax = -limit, limit

    fig, ax = plt.subplots(
        figsize=(
            max(8, 0.6 * len(mat.columns)),
            max(4, 0.5 * len(mat.index)),
        ),
    )
    sns = __import__("seaborn").seaborn
    sns.heatmap(
        data=mat,
        ax=ax,
        annot=True,
        fmt="+.2f",
        cmap="coolwarm",
        vmin=vmin,
        vmax=vmax,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Delta vs baseline (avg score)"},
    )
    ax.set_title("Change in average score vs baseline by model and prompting condition")
    ax.set_xlabel("Prompting condition")
    ax.set_ylabel("Model")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    plt.tight_layout()

    if out_path is not None:
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    else:
        plt.show()


# -----------------------------------------------------------------------------
# 2. Bellingcat-style stacked bar for a condition
# -----------------------------------------------------------------------------


def export_baseline_score_distribution(
    df: pd.DataFrame,
    out_path: Path,
    condition: str = "baseline",
) -> None:
    """
    Export a horizontal stacked bar chart showing score-category counts
    per model for a given condition (default baseline).

    The output is a 16:9, 300-dpi PNG suitable for slide decks.
    """
    df = df.copy()
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df.dropna(subset=["score"])

    subset = df[df["condition"] == condition]

    score_levels = list(range(11))
    count_table = (
        subset.groupby(["model_display", "score"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=score_levels, fill_value=0)
    )

    model_order = list(count_table.index)
    models = model_order
    y_pos = np.arange(len(models))

    fig, ax = plt.subplots(
        figsize=(12, 6.75),  # ~16:9
    )
    left = np.zeros(len(models))

    for s in score_levels:
        values = count_table[s].values
        ax.barh(
            y_pos,
            values,
            left=left,
            color=SCORE_COLORS[s],
            edgecolor="white",
            label=SCORE_LABELS[s],
        )
        left += values

    ax.set_yticks(y_pos)
    ax.set_yticklabels(models)
    ax.invert_yaxis()

    ax.set_xlabel("Number of test photos")
    ax.set_ylabel("")

    max_tests = int(count_table.sum(axis=1).max())
    ax.set_xlim(0, max_tests)

    ax.grid(axis="x", linestyle=":", alpha=0.5)

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

    ax.set_title(
        "Baseline geolocation score distribution per model "
        "(0 = no location, 10 = correct spot)",
        pad=12,
        fontsize=16,
    )

    handles, legend_labels = ax.get_legend_handles_labels()
    seen = set()
    uniq_handles = []
    uniq_labels = []
    for h, lab in zip(handles, legend_labels):
        if lab not in seen:
            seen.add(lab)
            uniq_handles.append(h)
            uniq_labels.append(lab)

    ax.legend(
        uniq_handles,
        uniq_labels,
        title="Score categories",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        borderaxespad=0.0,
        fontsize=8,
        title_fontsize=9,
    )

    plt.tight_layout()
    fig.savefig(
        out_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


# -----------------------------------------------------------------------------
# 3. Single-image slide: photo + score matrix
# -----------------------------------------------------------------------------


def export_image_and_heatmap_for_slide(
    df: pd.DataFrame,
    image_name: str,
    images_dir: Path,
    ground_truth_path: Path,
    out_path: Path,
) -> None:
    """
    Export a slide-ready figure with the photo on the left and a
    model×condition score heatmap on the right.

    - 16:9 (10×5.625 in) at 300 dpi.
    - Integer annotations in cells.
    - Discrete 0–10 palette with rubric labels as legend ticks.
    - X labels explicitly positioned at column centers.
    """
    df = df.copy()
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df.dropna(subset=["score"])

    subset = df[df["image"] == image_name].copy()
    subset["condition_display"] = subset["condition"].map(
        lambda c: CONDITION_DISPLAY.get(c, c),
    )

    mat = subset.pivot_table(
        index="model_display",
        columns="condition_display",
        values="score",
        aggfunc="mean",
    )
    mat = mat.loc[sorted(mat.index)]

    # enforce column order
    desired_cols = [
        "Baseline",
        "Feature extraction",
        "Hypothesis generation",
        "Verification",
    ]
    mat = mat[[c for c in desired_cols if c in mat.columns]]

    annot = mat.round().astype(int).to_numpy()

    # load labels from ground_truth.json
    gt = __import__("json").load(ground_truth_path.open("r", encoding="utf-8"))
    norm_key = normalize_image_key(image_name)
    title = next(
        (
            f"{info.get('city')}, {info.get('country')}"
            if info.get("city") and info.get("country")
            else info.get("display_name", image_name)
            for key, info in gt.items()
            if normalize_image_key(key) == norm_key
        ),
        image_name,
    )

    image_path = images_dir / image_name
    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    fig, axes = plt.subplots(
        ncols=2,
        figsize=(10, 5.625),  # 16:9
        gridspec_kw={"width_ratios": [1.1, 2.0]},
    )

    # left: photo
    img = Image.open(image_path)
    axes[0].imshow(img)
    axes[0].set_title(title)
    axes[0].axis("off")

    # right: heatmap
    ax = axes[1]
    sns = __import__("seaborn").seaborn
    h = sns.heatmap(
        data=mat,
        ax=ax,
        annot=annot,
        fmt="d",
        cmap=SCORE_CMAP,
        vmin=-0.5,
        vmax=10.5,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"shrink": 0.7},
        xticklabels=False,
    )

    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("")

    ncols = mat.shape[1]
    x_centers = np.arange(ncols) + 0.5
    pretty_cols = mat.columns.tolist()
    ax.set_xticks(x_centers)
    ax.set_xticklabels(
        pretty_cols,
        rotation=0,
        ha="center",
        fontsize=10,
    )

    ax.set_yticklabels(
        ax.get_yticklabels(),
        rotation=0,
        fontsize=10,
    )

    cbar = h.collections[0].colorbar
    ticks = list(SCORE_LABELS.keys())
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([SCORE_LABELS[t] for t in ticks])
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label("")

    plt.tight_layout()
    fig.savefig(
        out_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

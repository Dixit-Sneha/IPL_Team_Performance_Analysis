"""CLI entrypoint computing IPL statistical summaries and publication charts."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.ipl_analysis import (
    PHASE_ORDER,
    build_innings_summary,
    compute_phase_scoring,
    compute_statistical_comparison,
    compute_team_leaderboard,
    compute_toss_and_innings_stats,
    parse_cricsheet_zip,
)

CRICSHEET_IPL_URL = "https://cricsheet.org/downloads/ipl_csv2.zip"


def run_pipeline(zip_path: Path, out_dir: Path, visuals_dir: Path, seed: int = 42) -> dict:
    """Execute full IPL data processing, statistical inference, and plot export."""
    out_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir.mkdir(parents=True, exist_ok=True)

    deliveries, matches_df = parse_cricsheet_zip(zip_path)
    innings_df = build_innings_summary(deliveries, matches_df)
    stats = compute_statistical_comparison(innings_df, seed=seed)
    leaderboard = compute_team_leaderboard(innings_df, min_innings=30)
    toss_stats = compute_toss_and_innings_stats(matches_df)
    phase_df = compute_phase_scoring(deliveries, matches_df)

    seasonal = stats.pop("seasonal_table")
    leaderboard.to_csv(out_dir / "team_leaderboard.csv", index=False)
    phase_df.to_csv(out_dir / "phase_scoring_summary.csv", index=False)

    # Figure 1: Seasonal Mean Innings Runs + OLS Linear Fit
    fig1, ax1 = plt.subplots(figsize=(10, 4.8), dpi=150)
    ax1.plot(
        seasonal["year"],
        seasonal["mean_runs"],
        "o-",
        color="#171715",
        linewidth=2,
        label="Season Mean Innings Score",
    )
    slope = stats["ols_slope_runs_per_year"]
    x_vals = seasonal["year"].astype(float)
    intercept = float(seasonal["mean_runs"].mean() - slope * x_vals.mean())
    ax1.plot(
        x_vals,
        slope * x_vals + intercept,
        "--",
        color="#a8432a",
        linewidth=2,
        label=f"OLS Trend (+{slope:.2f} runs/yr, R2={stats['ols_r_squared']:.3f})",
    )
    ax1.set_title("IPL Regulation Innings Scoring Trend by Season")
    ax1.set_xlabel("Season Year")
    ax1.set_ylabel("Mean Total Runs (Incl. Extras)")
    ax1.grid(alpha=0.25)
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig(visuals_dir / "ipl_seasonal_scoring_trend.png", bbox_inches="tight")
    plt.close(fig1)

    # Figure 2: Franchise Win % & Scoring Consistency
    fig2, axes2 = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=150)
    lb_plot = leaderboard.sort_values("win_pct", ascending=True)
    axes2[0].barh(lb_plot["batting_team_norm"], lb_plot["win_pct"], color="#171715", alpha=0.88)
    axes2[0].set_title("Franchise Win Percentage (Min 30 Innings)")
    axes2[0].set_xlabel("Win Rate (%)")
    axes2[0].grid(axis="x", alpha=0.25)

    axes2[1].errorbar(
        lb_plot["avg_runs"],
        lb_plot["batting_team_norm"],
        xerr=lb_plot["std_runs"],
        fmt="o",
        color="#a8432a",
        ecolor="#69655d",
        capsize=3,
    )
    axes2[1].set_title("Scoring Mean +/- 1 Std Dev (Consistency)")
    axes2[1].set_xlabel("Average Innings Score")
    axes2[1].grid(axis="x", alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(visuals_dir / "ipl_team_comparison_and_consistency.png", bbox_inches="tight")
    plt.close(fig2)

    # Figure 3: Pre-2018 vs Post-2018 Score Distribution & Run Rate
    fig3, axes3 = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=150)
    sns.histplot(
        data=innings_df,
        x="total_runs",
        hue="period",
        kde=True,
        stat="density",
        common_norm=False,
        bins=28,
        ax=axes3[0],
        palette={"Pre-2018": "#171715", "Post-2018": "#a8432a"},
    )
    axes3[0].set_title("Innings Score Density (Pre-2018 vs Post-2018)")
    axes3[0].set_xlabel("Total Runs (Incl. Extras)")

    sns.boxplot(
        data=innings_df,
        x="period",
        y="run_rate",
        hue="period",
        legend=False,
        ax=axes3[1],
        palette={"Pre-2018": "#d6d3cb", "Post-2018": "#a8432a"},
    )
    axes3[1].set_title("True Legal-Ball Run Rate by Period")
    axes3[1].set_xlabel("")
    axes3[1].set_ylabel("Runs per Over")
    fig3.tight_layout()
    fig3.savefig(visuals_dir / "ipl_period_and_run_rate.png", bbox_inches="tight")
    plt.close(fig3)

    # Figure 4: Powerplay / Middle / Death Phase Run-Rate Evolution
    fig4, ax4 = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    sns.barplot(
        data=phase_df,
        x="phase",
        y="run_rate",
        hue="period",
        order=PHASE_ORDER,
        hue_order=["Pre-2018", "Post-2018"],
        palette={"Pre-2018": "#4a4842", "Post-2018": "#a8432a"},
        ax=ax4,
    )
    for container in ax4.containers:
        ax4.bar_label(container, fmt="%.2f", padding=3, fontsize=9)
    ax4.set_title("IPL Run-Rate Shift by Match Phase (Pre-2018 vs Post-2018)")
    ax4.set_xlabel("Innings Phase")
    ax4.set_ylabel("Runs per Over (RPO)")
    ax4.set_ylim(0, float(phase_df["run_rate"].max()) * 1.18)
    ax4.grid(axis="y", alpha=0.25)
    ax4.legend(title="Era")
    fig4.tight_layout()
    fig4.savefig(visuals_dir / "ipl_phase_scoring.png", bbox_inches="tight")
    plt.close(fig4)

    summary = {
        "matches_count": len(matches_df),
        "regulation_innings_count": len(innings_df),
        "year_min": int(innings_df["year"].min()),
        "year_max": int(innings_df["year"].max()),
        "statistical_comparison": stats,
        "toss_and_innings": toss_stats,
        "phase_scoring": [
            {
                "period": str(row["period"]),
                "phase": str(row["phase"]),
                "total_runs": int(row["total_runs"]),
                "legal_balls": int(row["legal_balls"]),
                "run_rate": round(float(row["run_rate"]), 2),
                "boundary_rate_pct": round(float(row["boundary_rate_pct"]), 2),
            }
            for _, row in phase_df.iterrows()
        ],
        "top_franchises": [
            {
                "team": str(row["batting_team_norm"]),
                "innings": int(row["innings_played"]),
                "wins": int(row["wins"]),
                "win_pct": round(float(row["win_pct"]), 2),
                "avg_runs": round(float(row["avg_runs"]), 2),
                "std_runs": round(float(row["std_runs"]), 2),
                "avg_run_rate": round(float(row["avg_run_rate"]), 2),
            }
            for _, row in leaderboard.iterrows()
        ],
    }
    (out_dir / "ipl_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IPL Team Performance Analysis pipeline.")
    parser.add_argument("--zip", type=Path, default=None, help="Optional path to Cricsheet ipl_csv2.zip")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    out_dir = root / "outputs"
    visuals_dir = root / "visuals"
    out_dir.mkdir(parents=True, exist_ok=True)

    zip_path = args.zip if args.zip else (out_dir / "ipl_csv2.zip")
    if not zip_path.exists():
        print(f"Downloading Cricsheet IPL CSV2 dataset from {CRICSHEET_IPL_URL}...")
        urllib.request.urlretrieve(CRICSHEET_IPL_URL, zip_path)

    summary = run_pipeline(zip_path, out_dir, visuals_dir, seed=42)
    sc = summary["statistical_comparison"]
    print(
        f"Analyzed {summary['matches_count']} matches ({summary['year_min']}-{summary['year_max']}) | "
        f"Pre-2018={sc['pre_2018_mean_runs']} vs Post-2018={sc['post_2018_mean_runs']} "
        f"(d={sc['cohens_d']}, R2={sc['ols_r_squared']})"
    )


if __name__ == "__main__":
    main()

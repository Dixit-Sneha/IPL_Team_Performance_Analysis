"""Reproducible IPL scoring, consistency, toss, and statistical trend analysis."""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import mannwhitneyu, shapiro

TEAM_ALIASES: dict[str, str] = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}


def normalize_team_name(name: str) -> str:
    """Normalize known IPL franchise rebrands into unified franchise labels."""
    clean = str(name).strip()
    return TEAM_ALIASES.get(clean, clean)


def _extract_year(season_val: str | int, date_val: str) -> int:
    """Extract integer calendar/IPL start year cleanly from date or Cricsheet season strings."""
    parsed = pd.to_datetime(date_val, errors="coerce")
    if pd.notna(parsed):
        return int(parsed.year)
    s = str(season_val).split("/")[0]
    digits = "".join(ch for ch in s if ch.isdigit())
    return int(digits[:4]) if len(digits) >= 4 else 0


def parse_cricsheet_zip(zip_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load delivery rows and match-level metadata from an official Cricsheet IPL CSV2 zip."""
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("all_matches.csv") as f:
            deliveries = pd.read_csv(f, low_memory=False)

        info_rows: list[dict[str, object]] = []
        for member in zf.namelist():
            if not member.endswith("_info.csv"):
                continue
            match_id = member.replace("_info.csv", "").split("/")[-1]
            raw = zf.read(member).decode("utf-8", errors="replace")
            teams: list[str] = []
            meta: dict[str, str] = {"match_id": match_id}
            for row in csv.reader(io.StringIO(raw)):
                if len(row) < 3 or row[0] != "info":
                    continue
                key, val = row[1], row[2]
                if key == "team":
                    teams.append(normalize_team_name(val))
                elif key in {
                    "season",
                    "date",
                    "venue",
                    "city",
                    "toss_winner",
                    "toss_decision",
                    "winner",
                    "winner_runs",
                    "winner_wickets",
                    "outcome",
                }:
                    meta[key] = val

            meta["match_id_int"] = int(match_id) if match_id.isdigit() else -1
            meta["team1"] = teams[0] if len(teams) > 0 else ""
            meta["team2"] = teams[1] if len(teams) > 1 else ""
            meta["winner_norm"] = normalize_team_name(meta.get("winner", "")) if meta.get("winner") else ""
            meta["toss_winner_norm"] = (
                normalize_team_name(meta.get("toss_winner", "")) if meta.get("toss_winner") else ""
            )
            meta["year"] = _extract_year(meta.get("season", ""), meta.get("date", ""))
            info_rows.append(meta)

    matches_df = pd.DataFrame(info_rows)
    return deliveries, matches_df


def build_innings_summary(deliveries: pd.DataFrame, matches_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate ball-by-ball records into regulation innings scores and true run rates."""
    reg = deliveries[deliveries["innings"].isin([1, 2])].copy()
    reg["batting_team_norm"] = reg["batting_team"].map(normalize_team_name)
    reg["bowling_team_norm"] = reg["bowling_team"].map(normalize_team_name)
    reg["delivery_runs"] = reg["runs_off_bat"].fillna(0) + reg["extras"].fillna(0)
    reg["is_legal_ball"] = (reg["wides"].fillna(0) == 0) & (reg["noballs"].fillna(0) == 0)

    agg = (
        reg.groupby(["match_id", "innings", "batting_team_norm", "bowling_team_norm"], as_index=False)
        .agg(
            total_runs=("delivery_runs", "sum"),
            legal_balls=("is_legal_ball", "sum"),
            wickets=("player_dismissed", lambda s: int(s.notna().sum())),
        )
    )
    agg = agg[agg["legal_balls"] > 0].copy()
    agg["overs_bowled"] = agg["legal_balls"] / 6.0
    agg["run_rate"] = agg["total_runs"] / agg["overs_bowled"]

    merge_cols = [
        c
        for c in [
            "match_id_int",
            "year",
            "date",
            "venue",
            "team1",
            "team2",
            "toss_winner_norm",
            "toss_decision",
            "winner_norm",
        ]
        if c in matches_df.columns
    ]
    merged = agg.merge(
        matches_df[merge_cols],
        left_on="match_id",
        right_on="match_id_int",
        how="inner",
    )
    merged["period"] = np.where(merged["year"] < 2018, "Pre-2018", "Post-2018")
    merged["won_match"] = merged["batting_team_norm"] == merged["winner_norm"]
    merged["won_toss"] = merged["batting_team_norm"] == merged["toss_winner_norm"]
    return merged


def compute_statistical_comparison(innings_df: pd.DataFrame, seed: int = 42) -> dict[str, object]:
    """Run normality, Mann-Whitney U, Cohen's d, Bootstrap CI, and OLS trend tests."""
    pre = innings_df[innings_df["period"] == "Pre-2018"]["total_runs"].to_numpy(dtype=float)
    post = innings_df[innings_df["period"] == "Post-2018"]["total_runs"].to_numpy(dtype=float)

    rng = np.random.default_rng(seed)
    pre_samp = pre if len(pre) <= 500 else rng.choice(pre, size=500, replace=False)
    post_samp = post if len(post) <= 500 else rng.choice(post, size=500, replace=False)
    pre_shapiro_p = float(shapiro(pre_samp)[1]) if len(pre_samp) >= 3 else None
    post_shapiro_p = float(shapiro(post_samp)[1]) if len(post_samp) >= 3 else None

    u_stat, mwu_p = mannwhitneyu(pre, post, alternative="two-sided")

    nx, ny = len(post), len(pre)
    pooled = np.sqrt(
        ((nx - 1) * np.var(post, ddof=1) + (ny - 1) * np.var(pre, ddof=1)) / (nx + ny - 2)
    )
    cohens_d = float((np.mean(post) - np.mean(pre)) / pooled)

    diffs = [
        float(np.mean(rng.choice(post, size=nx, replace=True)) - np.mean(rng.choice(pre, size=ny, replace=True)))
        for _ in range(1000)
    ]
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])

    seasonal = (
        innings_df.groupby("year", as_index=False)
        .agg(
            mean_runs=("total_runs", "mean"),
            mean_run_rate=("run_rate", "mean"),
            innings_count=("total_runs", "count"),
        )
        .sort_values("year")
    )
    X = sm.add_constant(seasonal["year"].astype(float))
    ols = sm.OLS(seasonal["mean_runs"].astype(float), X).fit()

    return {
        "pre_2018_count": len(pre),
        "post_2018_count": len(post),
        "pre_2018_mean_runs": round(float(np.mean(pre)), 2),
        "post_2018_mean_runs": round(float(np.mean(post)), 2),
        "pre_2018_mean_rr": round(
            float(innings_df[innings_df["period"] == "Pre-2018"]["run_rate"].mean()), 2
        ),
        "post_2018_mean_rr": round(
            float(innings_df[innings_df["period"] == "Post-2018"]["run_rate"].mean()), 2
        ),
        "shapiro_pre_p": pre_shapiro_p,
        "shapiro_post_p": post_shapiro_p,
        "mannwhitney_u": float(u_stat),
        "mannwhitney_p": float(mwu_p),
        "cohens_d": round(cohens_d, 3),
        "bootstrap_mean_diff": round(float(np.mean(diffs)), 2),
        "bootstrap_ci_95": [round(float(ci_low), 2), round(float(ci_high), 2)],
        "ols_r_squared": round(float(ols.rsquared), 4),
        "ols_slope_runs_per_year": round(float(ols.params["year"]), 3),
        "ols_p_value": float(ols.f_pvalue),
        "seasonal_table": seasonal,
    }


def compute_team_leaderboard(innings_df: pd.DataFrame, min_innings: int = 30) -> pd.DataFrame:
    """Rank active franchises by win percentage, average runs, run rate, and score std dev."""
    df = (
        innings_df.groupby("batting_team_norm", as_index=False)
        .agg(
            innings_played=("match_id", "count"),
            wins=("won_match", "sum"),
            avg_runs=("total_runs", "mean"),
            std_runs=("total_runs", "std"),
            avg_run_rate=("run_rate", "mean"),
        )
    )
    df = df[df["innings_played"] >= min_innings].copy()
    df["win_pct"] = (df["wins"] / df["innings_played"]) * 100.0
    df = df.sort_values(["win_pct", "avg_runs"], ascending=[False, False]).reset_index(drop=True)
    return df


def compute_toss_and_innings_stats(matches_df: pd.DataFrame) -> dict[str, float]:
    """Measure toss-to-win conversion and bat-first vs chase win splits on completed matches."""
    completed = matches_df[matches_df["winner_norm"].astype(bool)].copy()
    total = len(completed)
    if total == 0:
        return {"completed_matches": 0, "toss_win_match_win_pct": 0.0, "field_first_win_pct": 0.0}
    toss_won = (completed["toss_winner_norm"] == completed["winner_norm"]).mean() * 100.0
    field_pct = (completed["toss_decision"] == "field").mean() * 100.0
    chased_wins = (
        (completed["winner_wickets"].notna()).mean() * 100.0
        if "winner_wickets" in completed.columns
        else 0.0
    )
    return {
        "completed_matches": int(total),
        "toss_win_match_win_pct": round(float(toss_won), 2),
        "chose_field_pct": round(float(field_pct), 2),
        "chase_win_pct": round(float(chased_wins), 2),
    }


PHASE_ORDER = ["Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"]


def compute_phase_scoring(deliveries: pd.DataFrame, matches_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Powerplay (1-6), Middle (7-15), and Death (16-20) run rates across eras."""
    reg = deliveries[deliveries["innings"].isin([1, 2])].copy()
    over_idx = pd.to_numeric(reg["ball"].astype(str).str.split(".").str[0], errors="coerce")
    reg["over_idx"] = over_idx
    reg = reg[reg["over_idx"].between(0, 19, inclusive="both")].copy()
    reg["phase"] = np.select(
        [reg["over_idx"] <= 5, reg["over_idx"] <= 14],
        ["Powerplay (1-6)", "Middle (7-15)"],
        default="Death (16-20)",
    )
    reg["delivery_runs"] = reg["runs_off_bat"].fillna(0) + reg["extras"].fillna(0)
    reg["is_legal_ball"] = (reg["wides"].fillna(0) == 0) & (reg["noballs"].fillna(0) == 0)
    reg["is_boundary"] = reg["runs_off_bat"].fillna(0).isin([4, 6])

    merged = reg.merge(
        matches_df[["match_id_int", "year"]],
        left_on="match_id",
        right_on="match_id_int",
        how="inner",
    )
    merged["period"] = np.where(merged["year"] < 2018, "Pre-2018", "Post-2018")

    agg = (
        merged.groupby(["period", "phase"], as_index=False)
        .agg(
            total_runs=("delivery_runs", "sum"),
            legal_balls=("is_legal_ball", "sum"),
            boundaries=("is_boundary", "sum"),
        )
    )
    agg = agg[agg["legal_balls"] > 0].copy()
    agg["run_rate"] = agg["total_runs"] / (agg["legal_balls"] / 6.0)
    agg["boundary_rate_pct"] = (agg["boundaries"] / agg["legal_balls"]) * 100.0
    agg["phase"] = pd.Categorical(agg["phase"], categories=PHASE_ORDER, ordered=True)
    agg["period"] = pd.Categorical(agg["period"], categories=["Pre-2018", "Post-2018"], ordered=True)
    return agg.sort_values(["phase", "period"]).reset_index(drop=True)

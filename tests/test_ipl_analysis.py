"""Unit tests for IPL scoring, extras inclusion, true run-rate, and statistical tests."""

import zipfile
from pathlib import Path

import pandas as pd

from src.ipl_analysis import (
    build_innings_summary,
    compute_phase_scoring,
    compute_statistical_comparison,
    compute_team_leaderboard,
    normalize_team_name,
    parse_cricsheet_zip,
)


def _create_fixture_zip(path: Path) -> None:
    deliveries = pd.DataFrame(
        [
            # Match 1 (2015, Pre): Team A bats 6 legal balls + 1 wide, scores 10 bat + 1 extra = 11 runs -> RR = 11.0
            {"match_id": 1001, "season": "2015", "start_date": "2015-04-10", "venue": "V1", "innings": 1, "ball": 0.1, "batting_team": "Delhi Daredevils", "bowling_team": "Mumbai Indians", "runs_off_bat": 4, "extras": 0, "wides": 0, "noballs": 0, "player_dismissed": None},
            {"match_id": 1001, "season": "2015", "start_date": "2015-04-10", "venue": "V1", "innings": 1, "ball": 0.2, "batting_team": "Delhi Daredevils", "bowling_team": "Mumbai Indians", "runs_off_bat": 0, "extras": 1, "wides": 1, "noballs": 0, "player_dismissed": None},
            {"match_id": 1001, "season": "2015", "start_date": "2015-04-10", "venue": "V1", "innings": 1, "ball": 0.2, "batting_team": "Delhi Daredevils", "bowling_team": "Mumbai Indians", "runs_off_bat": 6, "extras": 0, "wides": 0, "noballs": 0, "player_dismissed": None},
            {"match_id": 1001, "season": "2015", "start_date": "2015-04-10", "venue": "V1", "innings": 1, "ball": 0.3, "batting_team": "Delhi Daredevils", "bowling_team": "Mumbai Indians", "runs_off_bat": 0, "extras": 0, "wides": 0, "noballs": 0, "player_dismissed": None},
            {"match_id": 1001, "season": "2015", "start_date": "2015-04-10", "venue": "V1", "innings": 1, "ball": 0.4, "batting_team": "Delhi Daredevils", "bowling_team": "Mumbai Indians", "runs_off_bat": 0, "extras": 0, "wides": 0, "noballs": 0, "player_dismissed": None},
            {"match_id": 1001, "season": "2015", "start_date": "2015-04-10", "venue": "V1", "innings": 1, "ball": 0.5, "batting_team": "Delhi Daredevils", "bowling_team": "Mumbai Indians", "runs_off_bat": 0, "extras": 0, "wides": 0, "noballs": 0, "player_dismissed": None},
            {"match_id": 1001, "season": "2015", "start_date": "2015-04-10", "venue": "V1", "innings": 1, "ball": 0.6, "batting_team": "Delhi Daredevils", "bowling_team": "Mumbai Indians", "runs_off_bat": 0, "extras": 0, "wides": 0, "noballs": 0, "player_dismissed": None},
            # Super Over (innings=3) must be excluded from regulation summary
            {"match_id": 1001, "season": "2015", "start_date": "2015-04-10", "venue": "V1", "innings": 3, "ball": 0.1, "batting_team": "Delhi Daredevils", "bowling_team": "Mumbai Indians", "runs_off_bat": 6, "extras": 0, "wides": 0, "noballs": 0, "player_dismissed": None},
            # Match 2 (2022, Post) & Match 3 (2023, Post)
            {"match_id": 1002, "season": "2022", "start_date": "2022-04-12", "venue": "V1", "innings": 1, "ball": 0.1, "batting_team": "Mumbai Indians", "bowling_team": "Delhi Capitals", "runs_off_bat": 12, "extras": 2, "wides": 0, "noballs": 0, "player_dismissed": None},
            {"match_id": 1003, "season": "2023", "start_date": "2023-04-15", "venue": "V1", "innings": 1, "ball": 0.1, "batting_team": "Delhi Capitals", "bowling_team": "Mumbai Indians", "runs_off_bat": 15, "extras": 1, "wides": 0, "noballs": 0, "player_dismissed": None},
            {"match_id": 1004, "season": "2016", "start_date": "2016-04-15", "venue": "V1", "innings": 1, "ball": 0.1, "batting_team": "Mumbai Indians", "bowling_team": "Delhi Capitals", "runs_off_bat": 8, "extras": 0, "wides": 0, "noballs": 0, "player_dismissed": None},
        ]
    )
    info1 = "version,2.4.0\ninfo,team,Delhi Daredevils\ninfo,team,Mumbai Indians\ninfo,season,2015\ninfo,date,2015/04/10\ninfo,toss_winner,Delhi Daredevils\ninfo,toss_decision,bat\ninfo,winner,Delhi Daredevils\n"
    info2 = "version,2.4.0\ninfo,team,Mumbai Indians\ninfo,team,Delhi Capitals\ninfo,season,2022\ninfo,date,2022/04/12\ninfo,toss_winner,Mumbai Indians\ninfo,toss_decision,bat\ninfo,winner,Mumbai Indians\n"
    info3 = "version,2.4.0\ninfo,team,Delhi Capitals\ninfo,team,Mumbai Indians\ninfo,season,2023\ninfo,date,2023/04/15\ninfo,toss_winner,Delhi Capitals\ninfo,toss_decision,bat\ninfo,winner,Delhi Capitals\n"
    info4 = "version,2.4.0\ninfo,team,Mumbai Indians\ninfo,team,Delhi Capitals\ninfo,season,2016\ninfo,date,2016/04/15\ninfo,toss_winner,Mumbai Indians\ninfo,toss_decision,bat\ninfo,winner,Mumbai Indians\n"

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("all_matches.csv", deliveries.to_csv(index=False))
        zf.writestr("1001_info.csv", info1)
        zf.writestr("1002_info.csv", info2)
        zf.writestr("1003_info.csv", info3)
        zf.writestr("1004_info.csv", info4)


def test_franchise_alias_normalization():
    assert normalize_team_name("Delhi Daredevils") == "Delhi Capitals"
    assert normalize_team_name("Kings XI Punjab") == "Punjab Kings"
    assert normalize_team_name("Chennai Super Kings") == "Chennai Super Kings"


def test_extras_and_legal_ball_run_rate_computed_accurately(tmp_path: Path):
    zp = tmp_path / "fixture.zip"
    _create_fixture_zip(zp)
    deliveries, matches = parse_cricsheet_zip(zp)
    innings = build_innings_summary(deliveries, matches)

    m1 = innings[innings["match_id"] == 1001]
    assert len(m1) == 1  # Super Over excluded
    assert int(m1.iloc[0]["total_runs"]) == 11  # includes 1 wide extra
    assert int(m1.iloc[0]["legal_balls"]) == 6
    assert abs(float(m1.iloc[0]["run_rate"]) - 11.0) < 1e-6


def test_statistical_comparison_and_leaderboard(tmp_path: Path):
    zp = tmp_path / "fixture.zip"
    _create_fixture_zip(zp)
    deliveries, matches = parse_cricsheet_zip(zp)
    innings = build_innings_summary(deliveries, matches)
    stats = compute_statistical_comparison(innings, seed=42)
    assert stats["post_2018_mean_runs"] > stats["pre_2018_mean_runs"]
    lb = compute_team_leaderboard(innings, min_innings=1)
    assert set(lb["batting_team_norm"]) == {"Delhi Capitals", "Mumbai Indians"}


def test_compute_phase_scoring_classifies_overs_and_periods():
    deliveries = pd.DataFrame(
        [
            {"match_id": 1, "innings": 1, "ball": 0.1, "runs_off_bat": 4, "extras": 0, "wides": 0, "noballs": 0},
            {"match_id": 1, "innings": 1, "ball": 7.2, "runs_off_bat": 1, "extras": 0, "wides": 0, "noballs": 0},
            {"match_id": 1, "innings": 1, "ball": 18.4, "runs_off_bat": 6, "extras": 0, "wides": 0, "noballs": 0},
            {"match_id": 2, "innings": 1, "ball": 1.1, "runs_off_bat": 6, "extras": 0, "wides": 0, "noballs": 0},
            {"match_id": 2, "innings": 1, "ball": 10.5, "runs_off_bat": 2, "extras": 0, "wides": 0, "noballs": 0},
            {"match_id": 2, "innings": 1, "ball": 19.2, "runs_off_bat": 4, "extras": 1, "wides": 1, "noballs": 0},
        ]
    )
    matches = pd.DataFrame([{"match_id_int": 1, "year": 2015}, {"match_id_int": 2, "year": 2024}])
    phase_df = compute_phase_scoring(deliveries, matches)
    assert set(phase_df["phase"]) == {"Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"}
    pre_pp = phase_df[(phase_df["period"] == "Pre-2018") & (phase_df["phase"] == "Powerplay (1-6)")].iloc[0]
    assert abs(float(pre_pp["run_rate"]) - 24.0) < 1e-6

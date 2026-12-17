# IPL Team Performance Analysis

A Python statistical and sports analytics project analyzing **Indian Premier League (IPL) scoring evolution, run rates, franchise consistency, and toss outcomes** across `1,243` matches (`2,480` regulation innings, `2008 - 2026`) sourced from official [Cricsheet](https://cricsheet.org/) open match records.

![IPL Seasonal Scoring Trend](visuals/ipl_seasonal_scoring_trend.png)

## Objectives & Key Improvements

- **Reproducible Open Data Pipeline (`src/ipl_analysis.py`, `src/cli.py`)**: Migrated data loading from deprecated private S3 links (`HTTP 403`) to official Cricsheet IPL CSV2 records (`all_matches.csv` + per-match `_info.csv` metadata) with local `--zip` execution support.
- **Corrected Cricket Scoring & Run-Rate Formulas**: Computes full team totals (`runs_off_bat + extras`) and true legal-ball run rates (`wides == 0 and noballs == 0`), excluding Super Over tie-breakers (`innings in (1, 2)`) and normalizing franchise rebrands (`Delhi Daredevils -> Delhi Capitals`, `Kings XI Punjab -> Punjab Kings`, `Royal Challengers Bangalore -> Royal Challengers Bengaluru`).
- **Statistical Inference & Trend Modeling**: Combines Shapiro-Wilk normality tests, Mann-Whitney U period tests, Cohen's `d` effect size, 1,000-iteration bootstrap confidence intervals, and OLS linear trend modeling across seasons.
- **Phase-Level Scoring Breakdown (`compute_phase_scoring`)**: Splits regulation innings into Powerplay (`Overs 1-6`), Middle (`Overs 7-15`), and Death (`Overs 16-20`) phases to isolate boundary-rate (`4s + 6s`) and run-rate acceleration between eras.
- **Franchise Consistency & Toss Analytics**: Benchmarks active franchises (`min 30 innings`) on win percentage, average score, score standard deviation, and toss/chasing conversion.

---

## Verified Findings (`1,243` Matches, `2008 - 2026`)

| Metric | Pre-2018 (`n = 1,270` innings) | Post-2018 (`n = 1,210` innings) | Comparison |
| --- | ---: | ---: | --- |
| **Mean Regulation Innings Score** | `152.87 runs` | `171.31 runs` | **`+18.43 runs`** (`95% Bootstrap CI: [15.89, 20.85]`) |
| **Mean True Legal-Ball Run Rate** | `8.04 RPO` | `8.95 RPO` | **`+0.91 RPO`** |
| **Mann-Whitney U Test** | `U = 528,071.0` | - | **`p = 2.03e-41`** (`Cohen's d = 0.556`) |
| **OLS Seasonal Trend** | `R² = 0.7409` | `+1.88 runs / season` | `F-test p = 2.25e-06` |

### Franchise Leaderboard Highlights (`Min 30 Innings`)

| Franchise | Innings | Wins | Win Rate | Mean Score +/- Std Dev | Mean RPO |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Gujarat Titans** | `77` | `47` | `61.04%` | `178.48 +/- 32.25` | `9.19` |
| **Chennai Super Kings** | `265` | `148` | `55.85%` | `164.49 +/- 31.03` | `8.46` |
| **Mumbai Indians** | `291` | `155` | `53.26%` | `163.57 +/- 31.80` | `8.52` |
| **Kolkata Knight Riders** | `278` | `140` | `50.36%` | `156.86 +/- 35.72` | `8.42` |
| **Royal Challengers Bengaluru** | `286` | `143` | `50.00%` | `161.86 +/- 37.69` | `8.62` |

Across `1,218` completed matches with a named winner, **toss winners chose to field `66.50%` of the time**, teams chasing won **`54.19%`**, and winning the toss yielded only a **`51.56%`** match win rate.

### Match Phase Evolution (`Pre-2018` vs `Post-2018`)

| Innings Phase | Pre-2018 RPO (Boundary %) | Post-2018 RPO (Boundary %) | Era Delta |
| --- | ---: | ---: | ---: |
| **Powerplay (`Overs 1-6`)** | `7.52` (`18.57%`) | `8.68` (`22.30%`) | **`+1.16 RPO`** |
| **Middle Overs (`Overs 7-15`)** | `7.56` (`13.08%`) | `8.35` (`15.50%`) | **`+0.79 RPO`** |
| **Death Overs (`Overs 16-20`)** | `9.68` (`19.36%`) | `10.45` (`22.20%`) | **`+0.77 RPO`** |

![IPL Phase Scoring Evolution](visuals/ipl_phase_scoring.png)
![Franchise Win Rate and Consistency](visuals/ipl_team_comparison_and_consistency.png)
![Period Distribution and Run Rate](visuals/ipl_period_and_run_rate.png)

---

## Repository Structure

```text
IPL_Team_Performance_Analysis/
├── .github/workflows/ci.yml
├── src/
│   ├── __init__.py
│   ├── ipl_analysis.py
│   └── cli.py
├── tests/
│   └── test_ipl_analysis.py
├── visuals/
│   ├── ipl_seasonal_scoring_trend.png
│   ├── ipl_team_comparison_and_consistency.png
│   ├── ipl_period_and_run_rate.png
│   └── ipl_phase_scoring.png
├── Sneha_Dixit_IPL_Team_Performance_Analysis.ipynb
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Setup & Execution

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest ruff

# Run lint & tests
ruff check src/ tests/
pytest tests/ -v

# Download official Cricsheet IPL CSV2 zip and regenerate outputs & charts
python -m src.cli
```

## Data Attribution
Match and ball-by-ball records analyzed via `src/cli.py` are provided as Open Data by [Cricsheet](https://cricsheet.org/) (`https://cricsheet.org/downloads/ipl_csv2.zip`).

# IPL Team Performance Analysis

A Python-based statistical analysis project that explores **Indian Premier League (IPL) team scoring patterns, performance trends, and match conditions** using historical match data. The project applies exploratory data analysis, hypothesis testing, statistical inference, and regression modeling to identify changes in scoring behavior across IPL seasons.

## Project Overview

This project analyzes IPL match and ball-by-ball data to study team scoring performance across different seasons and match conditions. Two datasets containing match-level and match-information data are combined and transformed to calculate team-level scores, run rates, match periods, playoff indicators, and home/away status.

The analysis compares IPL scoring patterns across:

* Pre-2018 vs Post-2018 seasons
* Playoff vs league matches
* Home vs away matches
* Different IPL teams
* IPL seasons over time

## Key Analysis

* **Data Cleaning & Feature Engineering**

  * Combined match-level and match-information datasets.
  * Converted match dates into datetime format.
  * Calculated total runs scored by each team per match.
  * Created run-rate and season/year features.
  * Classified matches into Pre-2018 and Post-2018 periods.
  * Created playoff and home/away indicators.

* **Exploratory Data Analysis**

  * Examined scoring distributions using histograms, KDE plots, boxplots, and violin plots.
  * Compared team scoring performance across different match types.
  * Analyzed seasonal scoring trends.
  * Compared performance of major IPL teams over time.

* **Normality Testing**

  * Applied the Shapiro–Wilk test to examine the distribution of team scores.
  * The analysis found statistically significant departures from normality for both Pre-2018 and Post-2018 scoring distributions.

* **Hypothesis Testing**

  * Used the **Mann–Whitney U test** to compare scoring and run-rate distributions.
  * Compared playoff vs league match performance.
  * Performed team-level comparisons where sufficient observations were available.
  * Compared Pre-2018 and Post-2018 scoring patterns.

* **Effect Size & Bootstrap Analysis**

  * Calculated **Cohen's d** to measure the magnitude of the difference between scoring periods.
  * Used bootstrap resampling to estimate a 95% confidence interval for the difference in average scores.

* **Correlation Analysis**

  * Examined relationships between total runs, run rate, season/year, and home/away status.
  * Generated a correlation matrix and heatmap.

* **Linear Regression**

  * Built an OLS regression model to analyze the relationship between IPL season and average team scoring.
  * The model achieved an **R² of 0.647**, indicating that approximately 64.7% of the variation in seasonal average scoring was explained by the linear time trend.
  * The year coefficient was **1.3488**, indicating an estimated upward trend in average team scoring over the analyzed period.

## Key Findings

The analysis found a statistically significant difference between Pre-2018 and Post-2018 scoring distributions, with a Mann–Whitney U test p-value of approximately **1.45 × 10⁻¹⁷**. The calculated Cohen's d was **0.39**, indicating a moderate effect size.

Bootstrap analysis estimated the mean scoring difference at approximately **11.91 runs**, with a **95% confidence interval of 9.39–14.81 runs**. This supports the observed increase in scoring between the two periods.

The regression analysis also identified a significant positive relationship between season/year and average team scoring, with **R² = 0.647** and a statistically significant model p-value of **0.000172**.

The notebook's interpretation indicates that IPL scoring has generally increased over the years, while home teams show a relatively small scoring advantage. It also notes that scoring distributions do not exhibit extreme volatility.

## Technologies Used

* **Python**
* **Pandas** – Data manipulation and analysis
* **NumPy** – Numerical computation
* **Matplotlib** – Data visualization
* **Seaborn** – Statistical visualization
* **SciPy** – Statistical tests and distributions
* **Statsmodels** – OLS regression analysis
* **Scikit-learn** – Resampling utilities

## Statistical Techniques

| Technique             | Purpose                                     |
| --------------------- | ------------------------------------------- |
| Shapiro–Wilk Test     | Test score distribution normality           |
| Mann–Whitney U Test   | Compare two independent score distributions |
| Cohen's d             | Measure effect size                         |
| Bootstrap Resampling  | Estimate confidence intervals               |
| Correlation Analysis  | Identify relationships between variables    |
| OLS Linear Regression | Model scoring trends over seasons           |

## Project Workflow

```text
IPL Match & Ball-by-Ball Data
            ↓
     Data Loading
            ↓
   Data Cleaning & Merging
            ↓
   Feature Engineering
            ↓
  ┌─────────┴──────────┐
  ↓                    ↓
EDA & Visualization   Statistical Testing
  ↓                    ↓
Team/Season Trends    Mann–Whitney U
Playoff Analysis      Shapiro–Wilk
Home/Away Analysis    Cohen's d
  └─────────┬──────────┘
            ↓
   Bootstrap Analysis
            ↓
   Correlation Analysis
            ↓
    Linear Regression
            ↓
  Performance Insights
```

## Dataset Features

The processed dataset includes variables such as:

* `match_id`
* `batting_team`
* `total_runs`
* `date`
* `venue`
* `team1`
* `team2`
* `Period`
* `run_rate`
* `year`
* `is_playoff`
* `home_team`
* `away_team`

The analysis also filters teams based on a minimum of **10 matches in both periods**, resulting in eight qualifying teams for the period comparison.

## Project Structure

```text
IPL-Team-Performance-Analysis/
│
├── Sneha_Dixit_IPL_Team_Performance_Analysis.ipynb
└── README.md
```

## How to Run

1. Clone the repository.
2. Open `Sneha_Dixit_IPL_Team_Performance_Analysis.ipynb` in Jupyter Notebook or Google Colab.
3. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn
```

4. Run the notebook cells sequentially.

> **Note:** The notebook loads the IPL datasets from a remote data source, so an active internet connection may be required when running the data-loading cells.

## Objective

The primary objective of this project is to demonstrate how **statistical analysis and data science techniques can be applied to sports data** to identify scoring trends, compare team performance, test hypotheses, quantify differences, and model how IPL scoring has evolved over time.

# ISSF Shooting Performance Prediction

## MSc Dissertation

**Data-Driven Analysis and Prediction of Performance in Competitive Shooting Using Machine Learning**

This repository contains the implementation and analysis code for an MSc dissertation investigating whether within-competition shooting patterns, competition context, and athlete experience provide useful predictive information about performance in ISSF 10m Air Rifle and 10m Air Pistol qualification events.

## Dataset

The study uses official ISSF competition results books covering **2015–2026**.

The final analytical dataset contains:

- 4,432 validated records
- 1,835 athletes
- 58 competitions
- 108 nations
- 10m Air Rifle and 10m Air Pistol
- Qualification-stage individual events

Team, mixed-team, final-stage, 25m and 50m events were excluded from the analysis.

## Prediction Target

The dependent variable is **second-half score**, defined as:

**Series 4 + Series 5 + Series 6**

Predictors use only information available before the second half of the qualification round.

## Predictor Blocks

Three predictor blocks are used:

1. **Series pattern**
   - Series 1–3
   - Mean, standard deviation and range
   - Series 3 − Series 1
   - Positions of the best and worst first-three series

2. **Competition context**
   - Sex
   - Age class
   - Competition tier
   - Year
   - Field size

3. **Athlete experience**
   - Prior appearances
   - Previous qualification performance statistics
   - Recency measures
   - Previous improvements and declines

## Models

The formal model comparison includes:

- Mean baseline
- Ridge Regression
- Random Forest
- XGBoost

Hyperparameters were fixed rather than tuned.

## Validation

Two validation approaches are used:

- **Athlete-grouped 5-fold validation**, which keeps observations from the same athlete within one fold.
- **Chronological validation**, which trains on earlier competitions and tests on later competitions.

Preprocessing is fitted within training partitions to avoid information leakage.

## Evaluation

The primary evaluation metric is **Mean Absolute Error (MAE)**.

Root Mean Squared Error (RMSE) and R² are also reported.

Competitive meaningfulness is assessed using a smallest worthwhile change derived from within-athlete variability.

## Explainable AI

Feature attribution is examined using:

- Permutation importance
- TreeSHAP

Agreement between the two attribution approaches is also assessed.

## How to run

Requires Python 3.12.

```bash
pip install -r requirements.txt
python issf_analysis_final.py            # full pipeline, stages 1–9
python issf_analysis_final.py --stage 6  # re-run one stage from cached data/
```

The full run (stage 1) needs the ISSF results books (.xlsx) in a folder
called `Excel/` beside the script. The results books are not included in
this repository. Stages 2–9 can be re-run from the cached CSV files in `data/`.

All random processes use seed 42. Hyperparameters are fixed in `models()`.
Outputs: tables in `data/`, figures in `figures/`.

## Repository Structure

```text
issf-shooting-performance-prediction/
├── README.md
├── requirements.txt
├── issf_analysis_final.py
├── data/
├── figures/
└── .gitignore
```


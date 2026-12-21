# NFL Player Tracking Analytics with PySpark

Distributed analysis of NFL Next Gen Stats tracking data: 22.6 million player positions recorded at 10 Hz, linked to play outcomes and Scouting Combine results. The project covers the full pipeline, from data quality checks and Parquet storage to motif-based clustering of receiver movements and pass completion prediction with Spark MLlib.

University project for *Distributed Data Analysis and Mining*, MSc in Data Science and Business Informatics, University of Pisa (A.Y. 2026/2027).
Team: Elena Fuschi, Sara Biavasco, Alessia La Conca.

📄 Full report: [Report_group_5_NFL_Big_Data_Bowl.pdf](Report_group_5_NFL_Big_Data_Bowl.pdf)

## Key results

| Question | Method | Result |
|---|---|---|
| **A1.** Which coverages let receivers get open? | Grouped aggregations on 44k receiver rows | Median separation at the throw is **3.1 yd vs zone** and **1.5 yd vs man** coverage. More separation means more completions (64-71% vs 53-55%), but not clearly more YAC or EPA. |
| **A2.** Do blitzes and fast get-offs produce sacks? | Comparisons within down-and-distance classes, 95% CIs | A blitz comes with **+2.1 pp sacks**, a fast get-off with +1.1 pp. No clear change in EPA. |
| **A3.** Does Combine speed show up in games? | Spearman rank correlation by role | Yes for interior linemen (**ρ = 0.53** with get-off), weak for receivers and edge rushers. |
| **M1.** Are there recurring movement patterns in receiver routes? | Matrix-profile motif discovery (STUMPY) distributed with `mapInPandas`, then K-Means and Bisecting K-Means | 11 motif groups found in 85.5% of 46k trajectories. **5 movement types**, K-Means silhouette **0.44** (random partition: −0.01). |
| **M2.** Can we predict pass completion at the moment of the throw? | Logistic regression and gradient-boosted trees, season-based cross-validation, time-based test split | Test **ROC-AUC 0.75** and accuracy 69% vs 0.50 and 62% for the baseline. Separation and route are the top predictors. |

## Data

NFL Big Data Bowl dataset from Kaggle: 9 linked tables, about 2.3 GB, 23.4 million rows, covering the 510 players of the 2023-2025 drafts over the 2023-2025 seasons.

| Table | One row is | Rows |
|---|---|---|
| `game_tracking_2023/24/25` | one player in one frame (10 Hz) | 22.65 M |
| `player_play` | one player in one play | 314,197 |
| `combine_tracking` | one player in one Combine drill frame | 463,189 |
| `games`, `players`, `combine_results`, `player_career_successes` | one game / player | 510-1,002 |

The raw CSV files are in `data/raw/`, stored with Git LFS:

```bash
git lfs install
git lfs pull
```

Alternatively, download them from Kaggle and place them in `data/raw/` with their original names.

## Pipeline highlights

- **Data quality.** Fixed a CSV parsing issue (multiline quoted text produced 327k rows instead of 314k), separated structural missing values from real ones, flagged off-field frames instead of deleting them, and removed the 0.8% of trajectories that could not be linked to a play.
- **Storage.** The three tracking CSVs are read once with an explicit schema and written as Parquet partitioned by season.
- **Feature engineering.** Coordinates are rotated so every offense attacks in the same direction, time is aligned to the snap, and each trajectory is collected into one time-ordered row (312k sequences), sorting only within each trajectory to avoid a global shuffle.
- **Modelling.** Leakage-aware setup: imputation fitted inside cross-validation folds, folds split by season, test set taken from the end of the 2025 season.

## Tech stack

Python 3.13 · PySpark 4.2 (Spark SQL, MLlib) · pandas · NumPy · PyArrow · SciPy · STUMPY · Matplotlib · Seaborn

## Repository structure

```
01_Data_Understanding/       one exploration notebook per table (01a-01g)
02_Data_Preparation/         02a CSV to Parquet, 02b trajectory cleaning, 02c sequences
03_analytic_questions/       03a-03c: analytical questions A1-A3
04_unsupervised_question.ipynb   M1: motif discovery and clustering
05_supervised_question.ipynb     M2: pass completion prediction
data/raw/                    original CSV files (Git LFS)
data/processed/              Parquet files created by the 02 notebooks
Report_group_5_NFL_Big_Data_Bowl.pdf
```

## How to run

```bash
conda create -n ddam -c conda-forge python=3.13 openjdk=17 pyspark=4.2 \
    pandas numpy pyarrow matplotlib seaborn scipy stumpy jupyter
conda activate ddam
```

Spark runs in local mode. Run the notebooks in this order:

1. `01_Data_Understanding`: exploration only, nothing is saved.
2. `02a` → `02b` → `02c`: they create `game_tracking.parquet` and `tracking_sequences.parquet` in `data/processed/`. 02b overwrites the file written by 02a, so to start over re-run 02a.
3. `03a`, `03b`, `03c`: they read only the raw CSV files.
4. `04_unsupervised_question` and `05_supervised_question`: they need the output of step 2.

## Limitations

Only drafted players from 2023-2025 are tracked (median 1-4 per play), so defender positions rely on measures precomputed in `player_play`. The analytical results are associations, not causal effects. See Section 4.2 of the report.

## GenAI usage

Generative AI (Claude) was used for coding support, chart code and the implementation of motif discovery. All numbers were checked against the notebook outputs; questions, modelling choices and interpretation are the team's own. Details in Section 5 of the report.

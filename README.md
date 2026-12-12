# WHO-LIFE: predicting and segmenting global lifestyles

> A 3-class classifier (Gradient Boosting, **0.81 macro-F1 and 0.81 accuracy on a held-out validation set**) plus a three-perspective clustering that produces **11 interpretable lifestyle segments**.

![Model comparison](images/model-comparison.png)

**Role:** data cleaning, feature selection, modelling, clustering · **Team:** Constança Matos, Diana Gomes, Inês Maneta, Maria Marques
**Context:** Machine Learning course project at NOVA IMS (Group 16, June 2025). Kaggle-style competition scored on **F1 macro**.
**Tools:** Python · pandas · scikit-learn · SciPy · seaborn · pycountry-convert

## Problem
Each citizen has 20+ features (spending, exercise, financial wellness, risk tolerance, education, etc.). **Task 1:** predict their lifestyle (*Health-Conscious*, *Investor* or *Fitness Enthusiast*, roughly balanced classes of about 2,750 each) for unseen citizens. **Task 2:** segment the population into actionable groups.

## Approach
**1. Cleaning**: constant variables dropped; incoherent values turned into missing; `?` and blanks standardised; duplicates checked; missing values filled with a **KNN imputer** (numeric) and mode (categorical). Outliers were **kept** (IQR removal would have deleted about 80% of rows) and handled with `RobustScaler`. The same preparation steps are then applied separately to the validation and test sets.
**2. Feature engineering and selection**: generation derived from date of birth; ordinal encoding; variance, Spearman/Kendall correlation, ANOVA, chi-squared and decision-tree importance combined to decide what to keep (10 features in the final model).
**3. Modelling**: 80/20 train/validation split (6,657 / 1,665); five models tuned with `GridSearchCV` on F1 macro.

| Model | CV F1 macro | Train F1 | Validation F1 |
|---|---|---|---|
| Logistic Regression | 0.707 | 0.707 | 0.724 |
| Decision Tree | 0.753 | 0.833 | 0.762 |
| KNN (excluded) | 0.766 | **1.000** | 0.773 |
| Gradient Boosting | 0.798 | 0.875 | 0.804 |
| MLP | 0.793 | 0.825 | 0.812 |

KNN's perfect training score was suspicious, and changing *k* did not change it, so it was excluded as probable overfitting. **Gradient Boosting** was chosen as the final model, which was retrained with `learning_rate=0.1, max_depth=5, min_samples_split=5, n_estimators=50`.

| Final model (validation, n = 1,665) | Precision | Recall | F1 |
|---|---|---|---|
| Health-Conscious | 0.77 | 0.69 | 0.73 |
| Investor | 0.72 | 0.84 | 0.78 |
| Fitness Enthusiast | 0.94 | 0.91 | 0.92 |
| **Macro average** | 0.81 | 0.81 | **0.81** |

Training F1 was 0.88, so there is a moderate train/validation gap. Weekly exercise hours (importance 0.35) and the financial wellness index (0.18) drive most predictions:

![Feature importance](images/feature-importance.png)

**4. Clustering**: K-Means and hierarchical clustering on three separate "perspectives": **financial** (k = 2), **wellness** (k = 3) and **socio-demographic** (k = 2), chosen with elbow, silhouette and R² plots. Combining them gives **11 final segments**, profiled by continent and generation, with an action plan in the report.

## Repository
```
who-life-lifestyle-ml/
├── notebooks/
│   ├── 01_classification_lifestyle.ipynb          # cleaning, feature selection, models, predictions
│   └── 02_clustering_lifestyle_segments.ipynb     # EDA, preprocessing, 3-perspective clustering
├── report/WHO-LIFE-ML-Report.pdf                  # full written report
├── images/
├── requirements.txt
└── README.md
```
Plot outputs from the clustering section were not saved inside notebook 02. Run it to reproduce them.

## Reproduce
```bash
pip install -r requirements.txt
mkdir data   # course datasets are not redistributed:
             #   notebook 01: world_citizens_target.csv, kaggle_test_citizens.csv
             #   notebook 02: world_citizens.csv
jupyter lab notebooks/
```
The notebooks read from `./data/` and mount Google Drive only when run in Colab.

## Notes and limitations
- The report's model table lists slightly different validation scores for MLP and Gradient Boosting than the notebook produces. The figures above are the notebook's computed outputs.
- Clusters describe this course dataset, not real populations.
- Test-set predictions were submitted to the course Kaggle competition. They are not included here.

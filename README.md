# Batch Cost Escalation: Early-Warning Model

Predicts how severe the cost overrun of a manufacturing batch will be (**Normal / Watch / High / Critical**) using only information available when the batch is produced. Plants can then review the riskiest batches before the overrun happens.

**Headline result:** if planners review the top 20% of batches ranked by the model's risk score, they catch **66% of High/Critical batches**. That is **3.3x better than reviewing at random**, measured on three months of data the model never saw during training.

![Cumulative capture curve](images/capture_curve.png)

---

## Problem

The data covers 5,000 production batches from 2025, plus monthly quality scores for 180 suppliers. The target, `Cost_Escalation_Level`, is ordered and imbalanced: 60% Normal, 20% Watch, 13% High and 7% Critical.

## Approach

```
raw batches + supplier quality
        |
 1. clean     fix supplier IDs (348 -> 180), remove 50 duplicate rows, check missingness, leakage audit
        |
 2. join      supplier quality on Supplier + Category + Month, with a documented fallback
        |
 3. EDA       Kruskal-Wallis + epsilon-squared, Spearman, Chi-square + Cramer's V
        |
 4. split     time-based: train Jan-Sep, holdout Oct-Dec (touched once)
        |
 5. models    baseline -> logistic regression / random forest / gradient boosting
              -> tuned -> compared on repeated CV with a "simplest within 1 std" rule
        |
 6. validate  holdout, bootstrap CI, seed sensitivity, month/shift/plant breakdown, KS drift
        |
 7. explain   permutation importance, partial dependence, business ranking table
```

### Key decisions
- **Leakage found and removed.** `Post_Overrun_Amount` is the target in disguise: a depth-3 tree on overrun/planned cost alone recovers the label with 94.5% accuracy. All three `Post_*` columns are known only after the batch finishes, so none of them are model inputs.
- **Time-based holdout.** The model will score future batches, so I tested it on a later period (Oct–Dec), not on random rows.
- **Metrics that fit the problem.** Macro-F1 is the main metric. I also report quadratic weighted kappa for the class ordering, within-one-level accuracy, and recall on High + Critical. Plain accuracy is shown for reference only.
- **Model selection.** All models are compared on 15 identical CV folds (5-fold, repeated 3 times, on a fresh seed after tuning). Models within one standard deviation of the best count as tied, and the simplest one wins.

## Results

| Model (5x3 repeated CV, Jan–Sep) | Macro-F1 | QWK | Within one level | Recall High+Critical |
| --- | --- | --- | --- | --- |
| Majority class baseline | 0.19 | 0.00 | 0.80 | 0.00 |
| **Logistic regression (selected)** | **0.55** | **0.72** | **0.95** | **0.76** |
| Random forest | 0.55 | 0.71 | 0.95 | 0.70 |
| Gradient boosting | 0.55 | 0.70 | 0.94 | 0.67 |

The three models tied within one standard deviation, so the simplest and most interpretable one was chosen: logistic regression.

**On the holdout (Oct–Dec, 1,224 batches):**
- Macro-F1 is **0.51** (95% bootstrap CI 0.47–0.54).
- QWK is **0.68**.
- **93%** of predictions are within one level of the truth.
- Recall on High + Critical is **0.75**.

Most errors fall between neighbouring levels, because the class boundaries are arbitrary cut-offs on a continuous overrun ratio.

![Confusion matrix](images/confusion_matrix.png)

| Batches reviewed | Severe cases caught | Hit rate | Lift vs random |
| --- | --- | --- | --- |
| Top 10% | 39% | 84% | 3.9x |
| Top 20% | 66% | 71% | 3.3x |
| Top 30% | 79% | 57% | 2.6x |

## What drives escalation

![Permutation importance](images/permutation_importance.png)

- **Machine downtime dominates**, and **scrap rate** comes second. Both are concrete triggers to escalate to maintenance or process engineering.
- **The night shift** has a higher share of High/Critical batches. It's a question for plant managers, not a conclusion.
- **Supplier risk, defects and late delivery** add a smaller signal. They support putting suppliers on a watch-list rather than switching suppliers.
- **Plant and product category** barely matter (Cramer's V close to 0).

## Stability checks
- Train, CV and holdout macro-F1 are 0.58, 0.55 and 0.51. The small gap shows no overfitting, and the holdout is a harder, later period.
- The KS drift test shows supplier metrics shifted in Oct–Dec (KS statistic 0.08–0.14), which helps explain why the holdout scores below CV.
- Macro-F1 stays between 0.48 and 0.54 across holdout months and product categories.

## Limitations
- Supplier metrics are joined on the same month as production. In a live system, last month's figures should be used.
- There is only one year of data, and the holdout covers three months.
- A regression on the overrun ratio, with the bands applied afterwards, is a natural next step.

## How to run

```bash
git clone https://github.com/Aritro-Ghosal-2026/batch-cost-escalation.git
cd batch-cost-escalation
pip install -r requirements.txt
jupyter notebook batch_cost_escalation.ipynb
```

Running the notebook end to end writes the trained model and batch risk scores to `outputs/`.

```
batch-cost-escalation/
├── batch_cost_escalation.ipynb   full analysis, with outputs
├── data/                         production_batches.csv, supplier_quality.csv
├── images/                       charts used in this README
├── requirements.txt
└── README.md
```

**Tools:** Python, pandas, scikit-learn, SciPy, seaborn, matplotlib

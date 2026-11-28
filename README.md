[README.md](https://github.com/user-attachments/files/35545724/README.md)
# Data Science Salaries: Predicting High vs Low Salary

Logistic regression project for **SDS 307 Modern Regression Analysis** (SDU, Fall 2026).

**Question:** which job characteristics (experience level, company location, job title, company size, employment type) increase the chance that a data professional earns an above-median salary?

## Key Results

| | Value |
|---|---|
| Full model test accuracy (21 features) | **0.735** |
| Precision / Recall / F1 | 0.719 / 0.745 / 0.732 |
| Simple model test accuracy (2 features) | **0.683** |
| Strongest predictors (Cramér's V with target) | company in the US (0.42), experience level (0.42) |

- A job at a **US company** has about **7.3 times higher odds** of a high salary than a non-US job (simple model, holding seniority fixed).
- A **senior-level** employee has about **3.7 times higher odds** of a high salary than a non-senior employee (holding location fixed).
- With only 2 of 21 features, the simple model gets close to the full model (0.683 vs 0.735).

## Dataset

- **File:** `ds_salaries.csv`, [Data Science Salaries 2023 (Kaggle)](https://www.kaggle.com/datasets/arnabchaki/data-science-salaries-2023)
- **Original source:** [aijobs.net salary survey](https://aijobs.net/salaries/download/), public domain (CC0)
- **Size:** 3,755 rows and 11 columns, years 2020–2023
- One row = one salary record of one employee in a given year

## Target Variable

`high_salary = 1` if `salary_in_usd` is above the median (**$130,000**), otherwise `0`.
After cleaning: 1,329 zeros (51.4%) and 1,255 ones (48.6%), so the classes are balanced.

## Methods

1. **Cleaning:** removed 1,171 duplicate rows (3,755 → 2,584); no missing values; dropped `salary`, `salary_currency` and `salary_in_usd` to avoid target leakage; kept the top 10 job titles and grouped the rest into "Other".
2. **Feature selection, step 1: Cramér's V.** `company_location` and `employee_residence` are almost the same information (V = 0.87), so both were replaced by one binary feature, `company_in_us`.
3. **Feature selection, step 2: correlation and VIF.** No pair with |r| > 0.8; all VIF < 10 (max ≈ 5.9), so no feature needed to be removed.
4. **Split:** 70/30 train/test, stratified, `random_state=42`; features standardized with `StandardScaler` (fitted on the training set only).
5. **Feature selection, step 3: SelectKBest (`f_classif`).** Chose the 2 features for the simple model: `company_in_us` and `experience_level_SE`.
6. **Models:** simple logistic regression (2 features) and full logistic regression (21 features).
7. **Regularization:** compared C = 0.01, 1 and 100 (L2 penalty); test accuracy was almost the same (0.733 / 0.735 / 0.735), so C = 1 was chosen.

## Feature Choice for the Simple Model

| Features | Accuracy | F1 |
|---|---|---|
| f_classif: company_in_us + exp_SE | 0.683 | 0.679 |
| chi2: exp_MI + exp_SE | 0.648 | 0.669 |
| random: work_year + emp_FT | 0.562 | 0.517 |
| full model (21 features) | 0.735 | 0.732 |

## Full Model: Confusion Matrix (test set, 776 rows)

| | Predicted 0 | Predicted 1 |
|---|---|---|
| **True 0** | 289 | 110 |
| **True 1** | 96 | 281 |

570 of 776 predictions are correct. The errors are balanced: 110 false positives and 96 false negatives.

## Files

| File | Description |
|---|---|
| `HW2_Toktasynov_Assanali1000_clean.ipynb` | Full analysis: code, charts, models |
| `HW2_Toktasynov_Assanali1000.pdf` | Written report |
| `ds_salaries.csv` | Dataset |

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn statsmodels
jupyter notebook HW2_Toktasynov_Assanali1000_clean.ipynb
```

## Limitations

- **Self-reported survey:** salaries are not verified.
- **Sampling bias:** most records come from the US, so the results may not hold for other countries.
- **Duplicates:** removing identical rows may also remove real employees with the same job and salary.
- **Binary target:** splitting salary at the median loses information compared to predicting the exact amount.
- **Limited features:** job title, level and location cannot explain all salary variation (accuracy 0.735).

## Author

**Assanali Toktasynov**, Data Science student at SDU
[LinkedIn](https://www.linkedin.com/in/assanali-toktasynov-1497292ba)

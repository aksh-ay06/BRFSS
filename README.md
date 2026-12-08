# Pollution and self-reported cancer (BRFSS 2023)

Does state-level industrial pollution help predict self-reported cancer? I combined BRFSS 2023 survey data (433,323 adults) with EPA P2 Mapping facility data and asked two questions: is pollution associated with cancer after adjusting for other factors, and does it improve prediction?

The survey-weighted regression finds significant associations, but they mostly reflect differences between states rather than an exposure effect. Adding pollution to an XGBoost classifier gives no improvement in prediction.

## Data

| Dataset | Records | Notes |
|---|---|---|
| BRFSS 2023 | 433,323 respondents, 43 of 350 columns kept | CDC survey with strata (`_STSTR`), PSUs (`_PSU`) and weights (`_LLCPWT`). Outcome `CHCOCNC1`: ever told you had melanoma or another type of cancer |
| EPA P2 Mapping | 69,416 facilities | TRI releases, GHG emissions, NEI criteria air pollutants, RCRA hazardous waste and DMR water load, summed by state and log-transformed |

429,700 respondents (99.2%) matched to state pollution data. The public BRFSS file only identifies the state, so every exposure variable is one value per state.

## Method

- **Descriptives and inference:** `samplics` for design-based estimates with Taylor-linearized standard errors, and survey-weighted logistic regression (`SurveyGLM`) with and without pollution terms.
- **Prediction:** an XGBoost pipeline (300 trees, depth 5, learning rate 0.05), trained with survey weights as sample weights. One version uses 36 individual features; the other adds 7 state-level EPA features (five log totals, the facility count and EPA's demographic index). The data is split 60/20/20 into train, validation and test sets, with 5-fold CV on the training set.
- **Interpretation:** SHAP (`TreeExplainer`) on 5,000 test respondents.

## Results

Weighted cancer prevalence is 7.92% (95% CI 7.76–8.08%). It rises from 0.9% at ages 18–24 to 20.1% at 65+, and by state ranges from about 10.4% (Montana, Maine) to 5.6% (Texas).

Across states, cancer prevalence barely correlates with the pollution totals. The strongest correlation is with EPA's demographic index, and it is negative:

![State-level pollution vs. cancer prevalence](figures/state-pollution-vs-cancer.png)

### Survey-weighted logistic regression

The model uses 392,747 complete cases and adjusts for age, sex, race, current smoking, arthritis, heart disease, education and urbanicity.

| Pollution variable (log) | Odds ratio | 95% CI | p-value |
|---|---|---|---|
| NEI air pollutant emissions | 1.22 | 1.18–1.26 | < 0.001 |
| TRI releases | 0.79 | 0.77–0.82 | < 0.001 |
| GHG emissions | 0.94 | 0.91–0.96 | < 0.001 |

![Selected odds ratios](figures/odds-ratios.png)

I don't read these as exposure effects:

- Two measures of industrial activity point in opposite directions, and neither correlates much with prevalence at the state level. They seem to work together as a contrast that tells states apart.
- Adding them changes the rest of the model a lot. The urban/rural odds ratio moves from 0.63 to 0.91, and the race coefficients shrink by half or more on the log scale. The three terms are acting as proxies for state fixed effects and absorb differences such as age structure and screening.
- Each variable has only about 50 distinct values, one per state. The strata are nested within states, so the design-based SEs probably understate the uncertainty for these state-level terms. A multilevel model with a state random intercept would be the right test.

Current smoking has an odds ratio below 1 even in the baseline model (OR 0.92) and becomes non-significant once pollution is added (p = 0.86). The likely reason is that `_RFSMOK3` puts former smokers in the "no" group, and people often quit after a diagnosis.

### Prediction

| Model | CV AUPRC | CV ROC-AUC | Test AUPRC | Test ROC-AUC | Lift over base rate |
|---|---|---|---|---|---|
| Individual features only | 0.2193 ± 0.0047 | 0.7946 ± 0.0074 | 0.2176 | 0.7992 | 2.77× |
| + state pollution | 0.2208 ± 0.0040 | 0.7944 ± 0.0068 | 0.2176 | 0.7989 | 2.77× |

![Weighted precision-recall curves](figures/pr-curve.png)

Pollution makes no real difference to prediction. Both models are well calibrated, up to their highest predicted probabilities of about 0.3. With the threshold set for 75% recall on the validation set, test precision is 18%.

By mean |SHAP|, age group is far ahead of everything else. Next come White race, education, sex and arthritis. RCRA waste is the only pollution feature in the top 20, in 18th place.

![Mean absolute SHAP values](figures/shap-importance.png)

## A note on PSU-grouped CV

The notebook uses `StratifiedGroupKFold` with `_PSU` as the group. In the 2023 public file every respondent has their own PSU (258,591 unique PSUs in 258,591 training rows), so the grouping does nothing and the folds are ordinary stratified folds. This doesn't affect the results, but an earlier version of this README described it as keeping survey clusters out of both train and test, and that was wrong.

## Limitations

- Cancer status is self-reported and lifetime, so it includes diagnoses from long before the period the emissions data covers, and recall bias is possible.
- The public BRFSS file only identifies the state. County or ZIP linkage needs the restricted files.
- The data is cross-sectional, so none of this is causal, and state-level confounding is likely.
- BRFSS doesn't cover people in institutions or without a phone.

## Next steps

1. Fit a multilevel logistic model with a state random intercept.
2. Adjust for state age structure and cancer screening (BRFSS asks about screening).
3. Look at specific cancers where exposure is plausible, such as lung cancer, rather than all cancers combined.

## Files

```
BRFSS2023.ipynb     analysis notebook
figures/            figures exported from the notebook
data/               BRFSS 2023 CSV/Parquet and the EPA P2 Mapping Excel files (not tracked)
pyproject.toml      dependencies (managed with uv)
```

Python 3.10, `samplics`, `xgboost`, `shap` and `scikit-learn`.

A write-up is also on my site: [akshayxcode.com/projects/brfss-pollution-cancer](https://akshayxcode.com/projects/brfss-pollution-cancer).

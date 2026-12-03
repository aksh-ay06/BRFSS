# Pollution and self-reported cancer (BRFSS 2023)

Does state-level industrial pollution help predict self-reported cancer? I combined BRFSS 2023 survey data (433,323 adults) with EPA P2 Mapping facility data and looked at two questions: is pollution associated with cancer after adjusting for other factors, and does it improve prediction? The answer to the first is yes and to the second is no.

## Data

| Dataset | Records | Notes |
|---|---|---|
| BRFSS 2023 | 433,323 respondents | CDC survey with strata (`_STSTR`), clusters (`_PSU`) and weights (`_LLCPWT`) |
| EPA P2 Mapping | 69,416 facilities | TRI releases, GHG emissions, NEI air pollutants, RCRA hazardous waste and DMR water pollution, summed by state |

429,700 respondents (99.2%) matched to state pollution data.

## Method

I used `samplics` for survey-weighted estimates with design-correct standard errors, and for a survey-weighted logistic regression (`SurveyGLM`). Pollution totals were log-transformed. For prediction I trained XGBoost with and without the pollution features, using `StratifiedGroupKFold` with PSUs as groups so that no survey cluster appears in both train and test, and looked at both models with SHAP. Survey weights are used throughout.

## Results

Weighted cancer prevalence is 7.92% (95% CI 7.76–8.08%). It rises steeply with age and also varies by state, race, sex and comorbidities.

The regression (392,747 complete cases) adjusts for age, sex, race, smoking, arthritis, heart disease, education and urbanicity:

| Pollution variable (log) | Odds ratio | 95% CI | p-value |
|---|---|---|---|
| NEI air pollutant emissions | 1.22 | 1.18–1.26 | < 0.001 |
| TRI releases | 0.79 | 0.77–0.82 | < 0.001 |
| GHG emissions | 0.94 | 0.91–0.96 | < 0.001 |

NEI emissions are positively associated with cancer. TRI releases and GHG emissions have inverse associations, which I think comes from confounding by other state characteristics, such as age structure or access to screening. Adding pollution moves the urban/rural odds ratio from 0.63 to 0.91. Smoking is no longer significant once pollution is added (p = 0.86), possibly because of collinearity with the state-level variables.

XGBoost, with 5-fold grouped cross-validation and a test set of 86,198 respondents:

| Model | CV AUPRC | CV ROC-AUC | Test AUPRC | Test ROC-AUC | Lift over base rate |
|---|---|---|---|---|---|
| Demographics only | 0.2193 | 0.7946 | 0.2176 | 0.7992 | 2.77× |
| Demographics + pollution | 0.2208 | 0.7944 | 0.2176 | 0.7989 | 2.77× |

Pollution makes no real difference to prediction. By mean |SHAP| the top predictors are age group (by a wide margin), arthritis, heart disease, physical health days and education, and the pollution variables rank low. Pollution measured at the state level is probably too coarse to help predict an individual's outcome.

## Limitations

- Cancer status is self-reported, so there may be recall bias.
- The public BRFSS file only identifies the state. County or ZIP linkage is only possible with the restricted files.
- The data is cross-sectional, so none of this is causal, and state-level confounding is likely.
- BRFSS doesn't cover people in institutions or without a phone.

## Files

```
BRFSS2023.ipynb     analysis notebook
data/               BRFSS 2023 CSV/Parquet and the EPA P2 Mapping Excel files (not tracked)
pyproject.toml      dependencies (managed with uv)
```

Python 3.10, `samplics`, `xgboost`, `shap` and `scikit-learn`.

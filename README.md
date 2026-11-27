# Forecasting UK Fashion Retail Sales with Macroeconomic and Digital Signals

MSc dissertation project that asks whether **macroeconomic indicators** and **digital search behaviour (Google Trends)** improve forecasts of UK fashion retail sales compared with a traditional seasonal time-series model.

Three models are trained on monthly data from **January 2010 to December 2022** and tested on the **24 months from January 2023 to December 2024**:

| Model | Inputs |
|---|---|
| **SARIMA(1,1,1)(1,1,1)₁₂**: baseline | Sales history only |
| **VAR(2)**: econometric | Sales, CPI inflation, Bank Rate, unemployment |
| **XGBoost**: machine learning | Macro variables + 5 Google Trends keywords + 3 monthly sales lags |

![Actual vs predicted](figures/actual_vs_predicted.png)

## Results (test set: Jan 2023 – Dec 2024)

| Model | RMSE | MAE | MAPE |
|---|---|---|---|
| SARIMA (baseline) | 4.42 | 3.46 | 3.49 % |
| VAR(2) + Macro | 26.36 | 19.56 | 20.34 % |
| **XGBoost + Digital Signals** | **3.53** | **3.02** | **3.10 %** |

- **XGBoost has the lowest error**, with RMSE about **20 % lower** than SARIMA.
- **VAR(2) performs poorly** over a 24-month horizon. The unrestricted VAR with lag order chosen by AIC (10 lags) was worse still (RMSE 74.5).
- A **Diebold–Mariano test** (squared-error loss) comparing SARIMA and XGBoost gives DM = 1.32, p = 0.20. On 24 test months, the gain in accuracy is **not statistically significant at the 5 % level**.
- **SHAP analysis** shows the most influential XGBoost features over the test period are Google search interest in **"online shopping"**, **unemployment**, **"ASOS"** searches and the **Bank Rate**. These rank ahead of the sales lags, which suggests digital and macro signals carry real predictive information.

<p float="left">
  <img src="figures/model_comparison.png" width="49%" />
  <img src="figures/shap_importance.png" width="49%" />
</p>

### Exploratory analysis

- The sales series is **stationary** over 2010–2024 (ADF p = 0.021, KPSS p ≥ 0.10).
- The series has a clear 12-month seasonal pattern (STL decomposition) and a sharp **COVID-19 collapse** in spring 2020: the index fell to 32.3, against a mean of about 95.

![Sales](figures/sales_plot.png)
![STL decomposition](figures/stl_decomposition.png)

## Data

All sources are public. The raw downloads are in `data/raw/`.

| File | Variable | Source |
|---|---|---|
| `retail_sales.csv` | **EAPX**: Retail sales index, textiles, clothing & footwear stores, volume, seasonally adjusted | ONS Retail Sales Index |
| `cpi.csv` | **D7G7**: CPI annual rate, all items (headline inflation) | ONS MM23 |
| `boe_rate.csv` | Official Bank Rate change dates, converted to the rate in force each month | Bank of England |
| `unemployment.csv` | **MGSX**: Unemployment rate, 16+, seasonally adjusted | ONS Labour Market Statistics |
| `google_trends.csv` | UK search interest for *fashion, clothing, online shopping, ASOS, Zara* | Google Trends (via `pytrends`) |

`data/processed/master_dataset.csv` is the merged monthly dataset: 180 months × 9 variables, with no missing values.

## Repository structure

```
.
├── src/
│   ├── forecasting_pipeline.py              # Clean end-to-end pipeline (data → models → figures/results)
│   └── dissertation.py                      # Original analysis script (exported from Google Colab)
├── data/
│   ├── raw/                                 # ONS, BoE and Google Trends downloads
│   └── processed/master_dataset.csv
├── figures/                                 # All charts used in the dissertation
├── results/
│   ├── model_results.csv                    # RMSE / MAE / MAPE per model
│   ├── test_forecasts.csv                   # Monthly actual vs forecast, 2023–2024
│   └── diebold_mariano.csv
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/Shir08/uk-fashion-retail-forecasting.git
cd uk-fashion-retail-forecasting
pip install -r requirements.txt
python src/forecasting_pipeline.py
```

The script regenerates everything in `data/processed/`, `figures/` and `results/`. It uses the cached Google Trends file. Delete `data/raw/google_trends.csv` to re-download it with `pytrends`.

`src/dissertation.py` is the original step-by-step analysis script, including the data-exploration steps. Run it from the repository root (`python src/dissertation.py`). It downloads Google Trends data live with `pytrends`, and it writes its outputs to the current folder.

## Methodology notes and limitations

- **Forecast setup differs between models.** SARIMA and VAR produce a 24-month multi-step forecast from the end of 2022. XGBoost uses the *actual* sales from the previous 1–3 months as features, so each of its test predictions is effectively a one-step-ahead forecast. This gives XGBoost an information advantage. A fully like-for-like comparison would use recursive multi-step XGBoost forecasts, or one-step-ahead rolling forecasts for SARIMA and VAR.
- **Short test window.** With only 24 test observations, the Diebold–Mariano test has low power.
- **COVID-19 shock.** The 2020 collapse sits in the training data and is not modelled explicitly. Adding an intervention dummy or excluding the period are natural extensions.
- **Significance result.** An earlier exploratory run of the Diebold–Mariano test reported p = 0.0003. That value could not be reproduced from a clean run. The figure above comes from `src/forecasting_pipeline.py`.

## Tech stack

Python · pandas · statsmodels (SARIMAX, VAR, STL, ADF/KPSS) · XGBoost · SHAP · scikit-learn · SciPy · Matplotlib · pytrends

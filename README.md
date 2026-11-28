# Forecasting UK Fashion Retail Sales

By [Shirley Jane](https://shirley-jane-portfolio.vercel.app) · [LinkedIn](https://www.linkedin.com/in/shirley-jane-sam-manohar-nargunam-99878a27b/)

This is my MSc dissertation at the University of Leeds. I wanted to see whether macroeconomic indicators and Google Trends search data help predict UK fashion retail sales better than a standard seasonal time-series model.

I trained three models on monthly data from January 2010 to December 2022 and tested them on the 24 months from January 2023 to December 2024:

| Model | Inputs |
|---|---|
| SARIMA(1,1,1)(1,1,1)12 (baseline) | Sales history only |
| VAR(2) | Sales, CPI inflation, Bank Rate, unemployment |
| XGBoost | The macro variables, 5 Google Trends keywords and the previous 3 months of sales |

![Actual vs predicted](figures/actual_vs_predicted.png)

## Results

| Model | RMSE | MAE | MAPE |
|---|---|---|---|
| SARIMA (baseline) | 4.42 | 3.46 | 3.49% |
| VAR(2) + macro | 26.36 | 19.56 | 20.34% |
| XGBoost + digital signals | 3.53 | 3.02 | 3.10% |

XGBoost had the lowest error, with an RMSE about 20% below SARIMA. VAR did badly over a 24-month horizon, and the version with the lag order picked by AIC (10 lags) was worse still (RMSE 74.5).

I also ran a Diebold-Mariano test to compare SARIMA and XGBoost. It gave DM = 1.32 and p = 0.20, so with only 24 test months the improvement is not statistically significant at the 5% level.

SHAP shows that the features XGBoost relied on most were search interest in "online shopping", unemployment, searches for "ASOS" and the Bank Rate. These ranked above the sales lags, so the digital and macro signals do seem to carry useful information.

<p float="left">
  <img src="figures/model_comparison.png" width="49%" />
  <img src="figures/shap_importance.png" width="49%" />
</p>

### Exploratory analysis

The sales series is stationary over 2010 to 2024 (ADF p = 0.021, KPSS p >= 0.10). It has a clear 12-month seasonal pattern, plus a sharp drop in spring 2020 when the index fell to 32.3 against a mean of about 95.

![Sales](figures/sales_plot.png)
![STL decomposition](figures/stl_decomposition.png)

## Data

All the data is public. The raw downloads are in `data/raw/`.

| File | Variable | Source |
|---|---|---|
| `retail_sales.csv` | EAPX: retail sales index, textiles, clothing & footwear stores, volume, seasonally adjusted | ONS Retail Sales Index |
| `cpi.csv` | D7G7: CPI annual rate, all items (headline inflation) | ONS MM23 |
| `boe_rate.csv` | Official Bank Rate change dates, converted to the rate in force each month | Bank of England |
| `unemployment.csv` | MGSX: unemployment rate, 16+, seasonally adjusted | ONS Labour Market Statistics |
| `google_trends.csv` | UK search interest for *fashion, clothing, online shopping, ASOS, Zara* | Google Trends (via `pytrends`) |

`data/processed/master_dataset.csv` is the merged monthly dataset: 180 months, 9 variables, no missing values.

## Repository structure

```
.
├── src/
│   ├── forecasting_pipeline.py              # end-to-end pipeline (data, models, figures, results)
│   └── dissertation.py                      # original analysis script (exported from Colab)
├── data/
│   ├── raw/                                 # ONS, Bank of England and Google Trends downloads
│   └── processed/master_dataset.csv
├── figures/                                 # charts used in the dissertation
├── results/
│   ├── model_results.csv                    # RMSE, MAE and MAPE per model
│   ├── test_forecasts.csv                   # monthly actual vs forecast, 2023 to 2024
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

The script rebuilds everything in `data/processed/`, `figures/` and `results/` using the saved Google Trends file. Delete `data/raw/google_trends.csv` if you want it to download fresh data with `pytrends`.

`src/dissertation.py` is my original step-by-step analysis script, including the exploration steps. Run it from the repository root with `python src/dissertation.py`. It pulls Google Trends data live and writes its outputs to the current folder.

## Limitations

- The forecast setups are not identical. SARIMA and VAR forecast all 24 months ahead from the end of 2022, while XGBoost uses the actual sales from the previous 1 to 3 months, so each of its predictions is effectively one step ahead. That gives XGBoost an advantage. A fairer comparison would use recursive multi-step forecasts for XGBoost, or rolling one-step forecasts for SARIMA and VAR.
- 24 test months is a short window, so the Diebold-Mariano test has low power.
- The 2020 COVID shock is in the training data and I did not model it explicitly. An intervention dummy, or leaving the period out, would be the natural next step.
- An earlier exploratory run of the Diebold-Mariano test gave p = 0.0003, but I could not reproduce that in a clean run. The figures above come from `src/forecasting_pipeline.py`.

## Tech stack

Python, pandas, statsmodels, XGBoost, SHAP, scikit-learn, SciPy, Matplotlib, pytrends

## License

Released under the [MIT License](LICENSE).

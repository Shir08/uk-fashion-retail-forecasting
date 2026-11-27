"""
UK fashion retail sales forecasting: SARIMA vs VAR vs XGBoost.

End-to-end pipeline:
    1. Load and clean ONS retail sales (EAPX), CPI, BoE Bank Rate, unemployment
       and Google Trends data (monthly, Jan 2010 - Dec 2024)
    2. Exploratory analysis: trend plot, ADF / KPSS stationarity tests, STL decomposition
    3. Train three forecasting models on 2010-2022 and test on 2023-2024 (24 months)
         - SARIMA(1,1,1)(1,1,1,12)    univariate baseline
         - VAR(2)                     sales + CPI + Bank Rate + unemployment
         - XGBoost                    macro + Google Trends + 3 sales lags
    4. Evaluate (RMSE, MAE, MAPE), Diebold-Mariano test, SHAP feature importance

Run from the repository root:
    python src/forecasting_pipeline.py
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from scipy import stats
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.api import VAR
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
for d in (PROCESSED, FIGURES, RESULTS):
    d.mkdir(parents=True, exist_ok=True)

START, END = "2010-01-01", "2024-12-31"
TEST_MONTHS = 24


# --------------------------------------------------------------------------- #
# 1. Data loading
# --------------------------------------------------------------------------- #
def load_ons_monthly(path, column=1, series_code=None):
    """Read an ONS time-series CSV and return its monthly rows ('YYYY MON') as a Series."""
    raw = pd.read_csv(path, header=None, low_memory=False)
    if series_code is not None:
        codes = raw.iloc[1, :]
        column = codes[codes == series_code].index[0]
    labels = raw.iloc[:, 0].astype(str)
    monthly = raw[labels.str.match(r"^\d{4} [A-Z]{3}$")]
    s = pd.Series(
        pd.to_numeric(monthly.iloc[:, column], errors="coerce").values,
        index=pd.to_datetime(monthly.iloc[:, 0], format="%Y %b"),
    ).dropna()
    return s[START:END]


def load_boe_rate(path):
    """Bank Rate change events -> month-start series (rate in force on the 1st)."""
    boe = pd.read_csv(path)
    boe.columns = ["date", "rate"]
    boe["date"] = pd.to_datetime(boe["date"], format="%d %b %y")
    boe = boe.set_index("date").sort_index()["rate"].astype(float)
    months = pd.date_range(START, END, freq="MS")
    return pd.Series([boe[boe.index <= m].iloc[-1] for m in months], index=months)


def load_google_trends(path):
    """Google Trends interest for UK fashion keywords (cached CSV; fetched with pytrends if missing)."""
    keywords = ["fashion", "clothing", "online shopping", "ASOS", "Zara"]
    if not path.exists():
        from pytrends.request import TrendReq

        pt = TrendReq(hl="en-GB", tz=0)
        pt.build_payload(keywords, cat=0, timeframe=f"{START} {END}", geo="GB")
        pt.interest_over_time().drop(columns=["isPartial"], errors="ignore").to_csv(path)
    return pd.read_csv(path, index_col=0, parse_dates=True)[keywords]


sales = load_ons_monthly(RAW / "retail_sales.csv", series_code="EAPX").rename("sales")
cpi = load_ons_monthly(RAW / "cpi.csv").rename("cpi")
unemployment = load_ons_monthly(RAW / "unemployment.csv").rename("unemployment")
rate = load_boe_rate(RAW / "boe_rate.csv").rename("rate")
trends = load_google_trends(RAW / "google_trends.csv")

master = pd.concat([sales, cpi, rate, unemployment], axis=1).join(trends, how="left")
master.index.name = "date"
master.to_csv(PROCESSED / "master_dataset.csv")
print(f"Master dataset: {master.shape[0]} months x {master.shape[1]} variables, "
      f"{int(master.isna().sum().sum())} missing values")

# --------------------------------------------------------------------------- #
# 2. Exploratory analysis
# --------------------------------------------------------------------------- #
plt.figure(figsize=(14, 5))
plt.plot(master.index, master["sales"], color="steelblue", linewidth=1.5)
plt.axvline(pd.Timestamp("2020-03-01"), color="red", linestyle="--", label="COVID-19 lockdown")
plt.title("UK Fashion Retail Sales Volume Index (EAPX) 2010–2024")
plt.xlabel("Date"); plt.ylabel("Volume Index"); plt.legend(); plt.tight_layout()
plt.savefig(FIGURES / "sales_plot.png", dpi=150); plt.close()

adf_p = adfuller(master["sales"])[1]
kpss_p = kpss(master["sales"], regression="ct")[1]
print(f"ADF p-value:  {adf_p:.4f} -> {'stationary' if adf_p < 0.05 else 'non-stationary'}")
print(f"KPSS p-value: {kpss_p:.4f} -> {'stationary' if kpss_p > 0.05 else 'non-stationary'}")

fig = STL(master["sales"], period=12).fit().plot()
fig.set_size_inches(14, 10); plt.tight_layout()
plt.savefig(FIGURES / "stl_decomposition.png", dpi=150); plt.close()

# --------------------------------------------------------------------------- #
# 3. Models  (train: 2010-01 .. 2022-12, test: 2023-01 .. 2024-12)
# --------------------------------------------------------------------------- #
def metrics(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    return {
        "RMSE": np.sqrt(mean_squared_error(actual, pred)),
        "MAE": np.mean(np.abs(actual - pred)),
        "MAPE (%)": np.mean(np.abs((actual - pred) / actual)) * 100,
    }


train, test = master["sales"][:-TEST_MONTHS], master["sales"][-TEST_MONTHS:]
print(f"Train: {train.index[0]:%b %Y} – {train.index[-1]:%b %Y} ({len(train)} months)")
print(f"Test:  {test.index[0]:%b %Y} – {test.index[-1]:%b %Y} ({len(test)} months)")

# SARIMA baseline
sarima = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)).fit(disp=False)
pred_sarima = sarima.forecast(TEST_MONTHS)

# VAR(2) with macro variables
var_cols = ["sales", "cpi", "rate", "unemployment"]
var_train = master[var_cols][:-TEST_MONTHS]
var_fit = VAR(var_train).fit(2)
pred_var = var_fit.forecast(var_train.values[-2:], steps=TEST_MONTHS)[:, 0]

# XGBoost with macro + Google Trends + sales lags
feat = master.copy()
for lag in (1, 2, 3):
    feat[f"sales_lag{lag}"] = feat["sales"].shift(lag)
feat = feat.dropna()
X, y = feat.drop(columns="sales"), feat["sales"]
X_train, X_test = X[:-TEST_MONTHS], X[-TEST_MONTHS:]
y_train, y_test = y[:-TEST_MONTHS], y[-TEST_MONTHS:]
xgb = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
xgb.fit(X_train, y_train)
pred_xgb = xgb.predict(X_test)

# --------------------------------------------------------------------------- #
# 4. Evaluation
# --------------------------------------------------------------------------- #
results = pd.DataFrame(
    [
        {"Model": "SARIMA (baseline)", **metrics(test, pred_sarima)},
        {"Model": "VAR(2) + Macro", **metrics(test, pred_var)},
        {"Model": "XGBoost + Digital Signals", **metrics(y_test, pred_xgb)},
    ]
)
results.to_csv(RESULTS / "model_results.csv", index=False)
print("\n" + results.round(3).to_string(index=False))

# Diebold-Mariano test (squared-error loss), SARIMA vs XGBoost
d = (test.values - pred_sarima.values) ** 2 - (y_test.values - pred_xgb) ** 2
dm_stat = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
dm_p = 2 * (1 - stats.t.cdf(abs(dm_stat), df=len(d) - 1))
print(f"\nDiebold-Mariano (SARIMA vs XGBoost): DM = {dm_stat:.3f}, p = {dm_p:.4f}")
pd.DataFrame([{"comparison": "SARIMA vs XGBoost", "dm_statistic": dm_stat, "p_value": dm_p}]).to_csv(
    RESULTS / "diebold_mariano.csv", index=False
)

# Forecast table
pd.DataFrame(
    {"actual": test.values, "sarima": pred_sarima.values, "var2": pred_var, "xgboost": pred_xgb},
    index=test.index,
).rename_axis("date").to_csv(RESULTS / "test_forecasts.csv")

# Figures
plt.figure(figsize=(14, 5))
plt.plot(test.index, test.values, label="Actual", color="black", linewidth=2)
plt.plot(test.index, pred_sarima.values, "--", label="SARIMA", color="steelblue")
plt.plot(test.index, pred_var, "--", label="VAR(2)", color="salmon")
plt.plot(test.index, pred_xgb, "--", label="XGBoost", color="green")
plt.title("Actual vs Predicted — Fashion Retail Sales (Jan 2023 – Dec 2024)")
plt.xlabel("Month"); plt.ylabel("Sales Volume Index"); plt.legend(); plt.tight_layout()
plt.savefig(FIGURES / "actual_vs_predicted.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(results["Model"], results["RMSE"], color=["steelblue", "salmon", "green"])
for bar, val in zip(bars, results["RMSE"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{val:.2f}", ha="center")
ax.set_title("Model Comparison — RMSE (lower is better)"); ax.set_ylabel("RMSE")
plt.tight_layout(); plt.savefig(FIGURES / "model_comparison.png", dpi=150); plt.close()

shap_values = shap.TreeExplainer(xgb).shap_values(X_test)
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
plt.title("Feature Importance (SHAP values) — XGBoost"); plt.tight_layout()
plt.savefig(FIGURES / "shap_importance.png", dpi=150, bbox_inches="tight"); plt.close()

print(f"\nDone. Figures -> {FIGURES.relative_to(ROOT)}/, results -> {RESULTS.relative_to(ROOT)}/")

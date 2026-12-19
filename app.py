from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.holtwinters import ExponentialSmoothing

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "dati_domanda.csv"

LABELS = {
    "panettone_tradizionale_1kg": "Panettone Tradizionale 1 kg",
    "colomba_artigianale_1kg": "Colomba Artigianale 1 kg",
    "creme_spalmabili": "Creme Spalmabili",
    "panettone_latta_dg_1kg": "Panettone Latta D&G 1 kg",
}

Z_SCORES = {0.85: 1.04, 0.90: 1.28, 0.95: 1.65, 0.99: 2.33}


@st.cache_data
def load_sales_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["data"] = pd.to_datetime(df["data"])
    return df


def adjust_series(values: np.ndarray, var_factor: float, seas_factor: float) -> np.ndarray:
    rng = np.random.default_rng(19)
    smooth = pd.Series(values).rolling(3, min_periods=1, center=True).mean().to_numpy()
    residual = values - smooth
    mean_val = float(np.mean(values))

    out = mean_val + (smooth - mean_val) * seas_factor + residual * var_factor
    if var_factor > 1.0:
        out = out + rng.normal(0, np.std(residual) * (var_factor - 1.0), size=len(values))
    return np.clip(out, 0.0, None)


def sma_forecast(y: np.ndarray, window: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    fitted = pd.Series(y).rolling(window, min_periods=1).mean().shift(1)
    fitted.iloc[0] = y[0]
    arr = fitted.to_numpy()
    return arr, np.repeat(arr[-1], horizon)


def ses_forecast(y: np.ndarray, alpha: float, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    fitted = np.zeros(len(y))
    fitted[0] = y[0]
    for i in range(1, len(y)):
        fitted[i] = alpha * y[i - 1] + (1.0 - alpha) * fitted[i - 1]
    return fitted, np.repeat(fitted[-1], horizon)


def hw_forecast(y: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    try:
        model = ExponentialSmoothing(
            y + 1.0,
            trend="add",
            seasonal="add",
            seasonal_periods=12,
            initialization_method="estimated",
        ).fit(optimized=True)
        fitted = np.clip(model.fittedvalues - 1.0, 0.0, None)
        future = np.clip(model.forecast(horizon) - 1.0, 0.0, None)
        return fitted, future
    except Exception:
        return ses_forecast(y, 0.35, horizon)


def error_metrics(actual: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    diff = actual - pred
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    valid = actual > 0
    mape = float(np.mean(np.abs(diff[valid] / actual[valid])) * 100) if np.any(valid) else 0.0
    return mae, rmse, mape


def wape(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sum(np.abs(actual - pred)) / np.sum(actual) * 100)


st.set_page_config(page_title="Fiasconaro - Domanda e Scorte", layout="wide")
st.title("Fiasconaro S.r.l. - Domanda e Scorte")

if not CSV_PATH.exists():
    st.error("File dati_domanda.csv non trovato nella cartella del progetto.")
    st.stop()

df = load_sales_data(CSV_PATH)
sku_cols = [c for c in LABELS if c in df.columns]

with st.sidebar:
    sku = st.selectbox("Articolo", sku_cols, format_func=lambda k: LABELS[k])
    methods = st.multiselect(
        "Modelli",
        ["SMA-3", "SES", "Holt-Winters"],
        default=["SMA-3", "SES", "Holt-Winters"],
    )
    var_factor = st.slider("Variabilita", 0.2, 2.5, 1.0, 0.1)
    seas_factor = st.slider("Stagionalita", 0.0, 2.0, 1.0, 0.1)
    lead_time = st.slider("Lead time (mesi)", 0.25, 6.0, 1.0, 0.25)
    service_lvl = st.select_slider("Livello di servizio", options=[0.85, 0.90, 0.95, 0.99], value=0.95)
    lot_months = st.slider("Copertura lotto (mesi)", 0.5, 4.0, 1.0, 0.5)

if not methods:
    st.warning("Seleziona almeno un modello.")
    st.stop()

horizon = 6
series = adjust_series(df[sku].to_numpy(dtype=float), var_factor, seas_factor)
dates = df["data"]
future_dates = pd.date_range(dates.iloc[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")

results = {}
if "SMA-3" in methods:
    results["SMA-3"] = sma_forecast(series, 3, horizon)
if "SES" in methods:
    results["SES"] = ses_forecast(series, 0.35, horizon)
if "Holt-Winters" in methods:
    results["Holt-Winters"] = hw_forecast(series, horizon)

fig = go.Figure()
fig.add_trace(go.Scatter(x=dates, y=series, mode="lines+markers", name="Storico"))
for name, (fit_vals, fut_vals) in results.items():
    fig.add_trace(go.Scatter(x=dates, y=fit_vals, mode="lines", name=f"{name} fit", line={"dash": "dot"}))
    fig.add_trace(go.Scatter(x=future_dates, y=fut_vals, mode="lines+markers", name=f"{name} +6m", line={"dash": "dash"}))
fig.update_layout(height=420, hovermode="x unified", xaxis_title="Mese", yaxis_title="Unita")
st.plotly_chart(fig, use_container_width=True)

TEST = 12  # ultimo anno tenuto fuori dalla stima
train, test = series[:-TEST], series[-TEST:]

rows = []
errori_test = {}
for name in results:
    if name == "SMA-3":
        _, pred = sma_forecast(train, 3, TEST)
    elif name == "SES":
        _, pred = ses_forecast(train, 0.35, TEST)
    else:
        _, pred = hw_forecast(train, TEST)
    errori_test[name] = test - pred
    rows.append({
        "Modello": name,
        "MAE (pezzi)": round(float(np.mean(np.abs(test - pred))), 1),
        "WAPE %": round(wape(test, pred), 1),
        "Media +6m": round(float(np.mean(results[name][1])), 1),
    })
tabella = pd.DataFrame(rows).sort_values("WAPE %")
st.dataframe(tabella, use_container_width=True, hide_index=True)
migliore = tabella.iloc[0]["Modello"]
st.caption(f"Errori misurati sull'ultimo anno, escluso dalla stima. Metodo migliore: {migliore}")

ref_name = migliore
ref_future_mean = float(np.mean(results[ref_name][1]))
z = Z_SCORES[service_lvl]

sigma_errore = float(np.std(errori_test[ref_name]))
safety_stock = z * sigma_errore * np.sqrt(lead_time)
cycle_stock = 0.5 * ref_future_mean * lot_months
seasonal_stock = float(np.mean(np.maximum(0.0, series - np.mean(series))))
rop = ref_future_mean * lead_time + safety_stock

c1, c2, c3, c4 = st.columns(4)
c1.metric("Scorta di ciclo", f"{cycle_stock:,.0f}")
c2.metric("Scorta di sicurezza", f"{safety_stock:,.0f}")
c3.metric("Scorta stagionale", f"{seasonal_stock:,.0f}")
c4.metric("Punto di riordino", f"{rop:,.0f}")

bar = go.Figure(
    go.Bar(
        x=["Ciclo", "Sicurezza", "Stagionale", "ROP"],
        y=[cycle_stock, safety_stock, seasonal_stock, rop],
    )
)
bar.update_layout(height=320, yaxis_title="Unita")
st.plotly_chart(bar, use_container_width=True)
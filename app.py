"""Gradio demo: pick a Rossmann store and date to compare forecasts and real sales.

    python app.py      (then open the printed local URL)
"""
import inspect

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd

from dataset import load
from evaluate import metrics, predict_model

MODEL_DIR = "results/rossmann/models"
RUNS = {
    "LSTM (baseline)": "lstm_s42",
    "S-CNN-LSTM": "s_cnn_lstm_s42",
    "P-CNN-LSTM": "p_cnn_lstm_s42",
    "P-CNN-LSTM + next-day features": "p_cnn_lstm_nextday_s42",
}

# predict the whole test period once at start-up
sales, is_open, features, ends = load("rossmann")
predictions = {}
for label, run in RUNS.items():
    dates, predicted = predict_model(f"{MODEL_DIR}/{run}.json", sales, features, ends, "test")
    predictions[label] = pd.DataFrame(predicted, index=dates, columns=sales.columns)

STORE_CHOICES = [int(s) for s in sales.columns]
DATE_CHOICES = [str(d.date()) for d in dates]
DEFAULT_STORE = STORE_CHOICES[0]
_open_dates = dates[(is_open.loc[dates, DEFAULT_STORE] == 1) & (sales.loc[dates, DEFAULT_STORE] > 0)]
DEFAULT_DATE = str(_open_dates[0].date()) if len(_open_dates) else DATE_CHOICES[0]


def forecast(store, date_str):
    day = pd.Timestamp(date_str)
    actual = sales.loc[dates, store]
    scored = ((is_open.loc[dates, store] == 1) & (actual > 0)).values   # Open Days only

    real_day = float(actual.loc[day])
    day_is_open = bool((is_open.loc[day, store] == 1) and (real_day > 0))
    status = "Open" if day_is_open else "Closed"

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(dates, actual, color="black", linewidth=2, label="Actual")
    day_rows = []
    metric_rows = []
    for label, pred in predictions.items():
        style = "--" if label.startswith("LSTM") else "-"
        ax.plot(dates, pred[store], linestyle=style, label=label)

        pred_day = float(pred.loc[day, store])
        pct_err = round(100 * abs(pred_day - real_day) / real_day, 2) if day_is_open else "N/A (Closed)"
        day_rows.append({
            "Model": label,
            "Date": date_str,
            "Status": status,
            "Real Sales": round(real_day, 2),
            "Forecasted Sales": round(pred_day, 2),
            "Difference": round(pred_day - real_day, 2),
            "Abs Error (%)": pct_err,
        })

        scores = metrics(actual.values, pred[store].values, scored)
        metric_rows.append({
            "Model": label,
            "MAE": round(scores["MAE"], 2),
            "RMSE": round(scores["RMSE"], 2),
            "MAPE (%)": round(scores["MAPE"], 2),
            "SMAPE (%)": round(scores["SMAPE"], 2),
        })

    ax.axvline(day, color="crimson", linestyle=":", linewidth=1.5, label=f"Selected day ({date_str})")
    ax.set_title(f"Store {store}: daily sales, May-July 2015")
    ax.set_ylabel("Sales")
    ax.legend()
    fig.tight_layout()
    return fig, pd.DataFrame(day_rows), pd.DataFrame(metric_rows)


_iface_params = inspect.signature(gr.Interface.__init__).parameters
_flag_kw = {"flagging_mode": "never"} if "flagging_mode" in _iface_params else {"allow_flagging": "never"}

demo = gr.Interface(
    fn=forecast,
    inputs=[
        gr.Dropdown(STORE_CHOICES, value=DEFAULT_STORE, label="Store"),
        gr.Dropdown(DATE_CHOICES, value=DEFAULT_DATE, label="Date (Test Period)"),
    ],
    outputs=[
        gr.Plot(label="Forecast vs Actual"),
        gr.Dataframe(label="Selected Day: Forecasted vs. Real Sales"),
        gr.Dataframe(label="Test-Period Metrics (Selected Store, Open Days)"),
    ],
    title="Rossmann Sales Forecasting with Hybrid CNN-LSTM",
    description="One-step-ahead forecasts on the May-July 2015 test period (seed 42 models).",
    **_flag_kw,
)

if __name__ == "__main__":
    demo.launch()

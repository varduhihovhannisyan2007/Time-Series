"""Streamlit interface: pick or upload data, forecast it, review past runs."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ts_forecasting.evaluation.anomaly import (  # noqa: E402
    detect_error_anomalies,
    summarize_anomalies,
)
from ts_forecasting.history.run_history import DEFAULT_DB, get_runs  # noqa: E402
from ts_forecasting.prediction.upload_forecast import (  # noqa: E402
    read_upload,
    run_upload,
)
from ts_forecasting.visualization.comparison import (  # noqa: E402
    load_run_forecast,
    plot_error_anomalies,
    plot_forecast_comparison,
)

SAMPLES = sorted((ROOT / "data/raw").glob("new_sample_data*.csv"))

st.set_page_config(page_title="Time Series Forecasting", layout="wide")
st.title("Time Series Forecasting")

with st.sidebar:
    st.header("Forecast settings")
    choice = st.radio("Data", ["Sample file", "Upload CSV"])
    if choice == "Sample file":
        source = st.selectbox("Sample", SAMPLES, format_func=lambda p: p.name)
        name = source.name if source else None
    else:
        source = st.file_uploader("CSV with date, value, feature_1, feature_2", ["csv"])
        name = source.name if source else None
    approach = st.selectbox("Model", ["windowed", "features"])
    horizon = st.number_input("Forecast horizon (days)", 1, 365, 28)
    window = st.number_input(
        "Window size (days)", 7, 90, 28, disabled=approach == "features",
        help="28 uses the saved model; other sizes train a new one on the "
        "reference data.",
    )
    run = st.button("Generate forecast", type="primary", width="stretch")

if run:
    try:
        if source is None:
            raise ValueError("Choose or upload a CSV file first.")
        data = read_upload(source)
        run_dir, forecast, metrics = run_upload(
            data, name, approach, int(horizon), int(window), root=ROOT
        )
        st.session_state["result"] = (run_dir.name, forecast, metrics)
    except Exception as error:
        st.session_state.pop("result", None)
        st.error(str(error))

if "result" in st.session_state:
    run_id, forecast, metrics = st.session_state["result"]
    st.success(f"Forecast saved. Run ID: {run_id}")
    if metrics:
        st.caption(f"Backtest on the last {metrics['n_scored_days']} days of the data")
        a, b, c = st.columns(3)
        a.metric("MAE", f"{metrics['MAE']:.2f}")
        b.metric("RMSE", f"{metrics['RMSE']:.2f}")
        c.metric("MAPE (%)", f"{metrics['MAPE (%)']:.2f}")
    else:
        st.caption("Not enough data for a backtest; no accuracy metrics.")
    st.line_chart(forecast.set_index("date")["predicted_value"])
    st.dataframe(forecast, width="stretch")
    st.download_button("Download forecast CSV", forecast.to_csv(index=False),
                       f"forecast_{run_id}.csv", "text/csv")

st.divider()
st.subheader("Run history")
runs = get_runs(ROOT / DEFAULT_DB)
if runs:
    st.dataframe(pd.DataFrame([{
        "Run": r["run_id"], "Created": r["created_at"],
        "Source": r["configuration"].get("source"), "Dataset": r["dataset_name"],
        "Model": r["model_name"], "Horizon": r["configuration"].get("horizon"),
        "Window": r["configuration"].get("window_size"),
        "MAE": r["metrics"].get("MAE"), "RMSE": r["metrics"].get("RMSE"),
        "Results": r["result_path"],
    } for r in runs]), width="stretch")
else:
    st.info("No runs saved yet.")

if len(runs) >= 2:
    st.divider()
    st.subheader("Compare forecasts")
    labels = {
        r["run_id"]: f"{r['model_name']} | h={r['configuration'].get('horizon')} "
        f"| {r['run_id']}"
        for r in runs
    }
    picked = st.multiselect("Runs to compare (2 or more)", list(labels),
                            format_func=labels.get)
    if len(picked) >= 2:
        by_id = {r["run_id"]: r for r in runs}
        loaded, problems = {}, []
        for run_id in picked:
            try:
                loaded[labels[run_id]] = load_run_forecast(
                    by_id[run_id]["result_path"], ROOT)
            except (OSError, ValueError) as error:
                problems.append(f"{run_id}: {error}")
        for problem in problems:
            st.warning(problem)
        if len(loaded) >= 2:
            st.pyplot(plot_forecast_comparison(loaded))
            st.dataframe(pd.DataFrame([{
                "Run": run_id, "MAE": by_id[run_id]["metrics"].get("MAE"),
                "RMSE": by_id[run_id]["metrics"].get("RMSE"),
                "MAPE (%)": by_id[run_id]["metrics"].get("MAPE (%)"),
            } for run_id in picked if labels[run_id] in loaded]), width="stretch")

            for label, frame in loaded.items():
                if "actual" not in frame.columns:
                    continue
                try:
                    flagged = detect_error_anomalies(frame)
                except ValueError as error:
                    st.caption(f"{label}: {error}")
                    continue
                found = summarize_anomalies(flagged)
                st.caption(f"{label}: {found['n_anomalies']} of {found['n_days']} "
                           "days have an unexpected error.")
                if found["n_anomalies"]:
                    st.pyplot(plot_error_anomalies(flagged, label))

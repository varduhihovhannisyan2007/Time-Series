"""Combined Markdown/HTML reporting for a saved forecast run."""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ts_forecasting.experiments.export import read_config

def build_report(run_dir, fmt="md", output=None):
    if fmt not in {"md", "html"}:
        raise ValueError("fmt must be 'md' or 'html'.")
    run_dir = Path(run_dir)
    forecast_path, metrics_path = run_dir / "forecast.csv", run_dir / "metrics.json"
    if not forecast_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError("Run must contain forecast.csv and metrics.json.")
    forecast = pd.read_csv(forecast_path, parse_dates=["date"])
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    config = read_config(run_dir)
    plot_dir = run_dir / "report_assets"
    plot_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(forecast["date"], forecast["predicted_value"], label="Forecast")
    if "actual" in forecast and forecast["actual"].notna().any():
        ax.plot(forecast["date"], forecast["actual"], label="Actual")
    ax.set(title="Forecast vs actual", xlabel="Date", ylabel="Value")
    ax.legend()
    fig.tight_layout()
    plot_path = plot_dir / "forecast.png"
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)
    rows = "\\n".join(f"| {k} | {v} |" for k, v in metrics.items())
    settings = "\\n".join(f"- **{k}:** {v}" for k, v in config.items())
    md = (f"# Forecast report: {run_dir.name}\\n\\n## Settings\\n\\n{settings}"
          f"\\n\\n## Metrics\\n\\n| Metric | Value |\\n|---|---:|\\n{rows}"
          f"\\n\\n## Forecast plot\\n\\n![Forecast vs actual](report_assets/forecast.png)"
          f"\\n\\n## Predictions\\n\\n{len(forecast)} forecast rows.")
    target = Path(output) if output else run_dir / f"report.{fmt}"
    target.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "md":
        target.write_text(md, encoding="utf-8")
    else:
        table = pd.DataFrame(list(metrics.items()), columns=["Metric", "Value"]).to_html(index=False)
        target.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>Forecast report</title>"
                          f"<style>body{{font:16px sans-serif;max-width:1000px;margin:3rem auto}}"
                          f"table{{border-collapse:collapse}}td,th{{padding:.5rem;border:1px solid #ccc}}</style>"
                          f"</head><body><h1>Forecast report: {run_dir.name}</h1><h2>Settings</h2>"
                          f"<pre>{settings}</pre><h2>Metrics</h2>{table}<h2>Forecast plot</h2>"
                          f"<img src='report_assets/forecast.png' style='max-width:100%'>"
                          f"<p>{len(forecast)} forecast rows.</p></body></html>", encoding="utf-8")
    return target

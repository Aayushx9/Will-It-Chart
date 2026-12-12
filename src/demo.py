"""Train the original feature/XGBoost workflow on a licensed data sample."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from src.will_it_chart import MODEL_FEATURES, train_xgboost


def main(data_path: str | None = None):
    root = Path(__file__).resolve().parents[1]
    data_path = Path(data_path) if data_path else root / "data" / "spotify_tracks_sample.csv"
    if not data_path.is_absolute():
        data_path = Path.cwd() / data_path
    if not data_path.is_file():
        raise FileNotFoundError(f"Missing sample dataset: {data_path}. See data/DATASET-SOURCE.md.")
    tracks = pd.read_csv(data_path)
    bundle, metrics = train_xgboost(tracks, n_estimators=300)
    model = bundle["model"]
    results = root / "results"; plots = root / "assets" / "plots"
    results.mkdir(exist_ok=True); plots.mkdir(parents=True, exist_ok=True)
    # Keep large arrays out of the summary JSON; chart inputs are written separately.
    chart_metrics = {key: value for key, value in metrics.items() if key not in {"classification_report", "fpr", "tpr", "confusion_matrix"}}
    chart_metrics.update({"target": "top-30% popularity vs bottom-40% popularity",
        "dataset_rows": int(len(tracks)), "features": MODEL_FEATURES,
        "interpretation": "Popularity label in the source catalog; not Billboard placement."})
    (results / "model-summary.json").write_text(json.dumps(chart_metrics, indent=2), encoding="utf8")
    (results / "roc-coordinates.json").write_text(json.dumps({"fpr": metrics["fpr"], "tpr": metrics["tpr"]}), encoding="utf8")
    (results / "confusion-matrix.json").write_text(json.dumps(metrics["confusion_matrix"]), encoding="utf8")
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ConfusionMatrixDisplay(np.asarray(metrics["confusion_matrix"]), display_labels=["Not hit", "Hit"]).plot(
        ax=ax, cmap="Greens", colorbar=False, values_format="d")
    ax.set_title("Popularity-class holdout · XGBoost"); fig.tight_layout()
    fig.savefig(plots / "will-it-chart-confusion.png", dpi=170); plt.close(fig)
    roc = json.loads((results / "roc-coordinates.json").read_text())
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(roc["fpr"], roc["tpr"], color="#26b879", lw=2.5, label=f"XGBoost · AUC {metrics['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], color="#88918a", ls="--", lw=1)
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate", title="Held-out discrimination")
    ax.legend(frameon=False); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(plots / "will-it-chart-roc.png", dpi=170); plt.close(fig)
    importance = pd.Series(model.feature_importances_, index=MODEL_FEATURES).sort_values().tail(12)
    importance.to_csv(results / "feature-importance.csv", header=["importance"])
    fig, ax = plt.subplots(figsize=(8.2, 5.1))
    importance.plot.barh(ax=ax, color="#26b879")
    ax.set(title="XGBoost gain-based feature importance", xlabel="Relative importance", ylabel="")
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    fig.savefig(plots / "will-it-chart-feature-importance.png", dpi=170); plt.close(fig)
    comparison = pd.Series({"Logistic regression": metrics["logistic_baseline_roc_auc"],
                            "XGBoost": metrics["roc_auc"]})
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    comparison.sort_values().plot.barh(ax=ax, color=["#a6b0a0", "#26b879"])
    ax.set(xlim=(0, 1), xlabel="ROC-AUC on the same held-out split", title="Linear baseline vs boosted trees")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="x", alpha=.18); fig.tight_layout()
    fig.savefig(plots / "will-it-chart-model-comparison.png", dpi=170); plt.close(fig)
    print(json.dumps(chart_metrics, indent=2))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)

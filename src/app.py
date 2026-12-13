"""Gradio application for the fitted Will It Chart popularity-class model."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.will_it_chart import MODEL_FEATURES, predict_hit_probability, train_xgboost

ROOT = Path(__file__).resolve().parents[1]
TRACK_SAMPLE = ROOT / "data" / "spotify_tracks_sample.csv"
BASE_FEATURES = ["danceability", "energy", "key", "loudness", "mode", "speechiness",
                 "acousticness", "instrumentalness", "liveness", "valence", "tempo"]


@lru_cache(maxsize=1)
def load_model_bundle():
    tracks = pd.read_csv(TRACK_SAMPLE)
    bundle, metrics = train_xgboost(tracks, n_estimators=300, seed=42)
    return bundle, metrics, tracks


def score_profile(track_name: str, *values):
    bundle, _, _ = load_model_bundle()
    song = dict(zip(BASE_FEATURES, map(float, values)))
    probability = predict_hit_probability(bundle, song)
    fig, ax = plt.subplots(figsize=(6.2, 4.2), subplot_kw={"projection": "polar"})
    keys = ["danceability", "energy", "valence", "acousticness", "speechiness", "liveness"]
    profile = [song[k] if k != "acousticness" else song[k] for k in keys]
    angles = np.linspace(0, 2 * np.pi, len(keys), endpoint=False).tolist()
    profile = profile + profile[:1]; angles += angles[:1]
    ax.plot(angles, profile, color="#26b879", lw=2)
    ax.fill(angles, profile, color="#26b879", alpha=.18)
    ax.set_xticks(angles[:-1], [k.replace("_", " ") for k in keys], fontsize=8)
    ax.set_ylim(0, 1); ax.set_title("Input audio-feature profile", pad=18)
    fig.tight_layout()
    return {"profile": track_name or "Untitled profile",
            "spotify_popularity_class_probability": probability,
            "predicted_class": "upper popularity group" if probability >= .5 else "lower popularity group",
            "label_definition": "Top 30% vs bottom 40% Spotify popularity; middle excluded.",
            "not_a_billboard_forecast": True}, fig


def model_importance_plot():
    bundle, metrics, _ = load_model_bundle()
    importance = pd.Series(bundle["model"].feature_importances_, index=MODEL_FEATURES).sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    importance.plot.barh(ax=ax, color="#2ca968")
    ax.set(title=f"XGBoost sample model · ROC-AUC {metrics['roc_auc']:.3f}", xlabel="Gain-based importance")
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    return fig


def build_demo():
    bundle, metrics, tracks = load_model_bundle()
    sample = tracks.iloc[0]
    with gr.Blocks(title="Will It Chart? · Music popularity study") as demo:
        gr.Markdown("# Will It Chart?\nScore an audio-feature profile with the actual fitted XGBoost model. This predicts a Spotify catalog popularity group—not Billboard placement or guaranteed chart success.")
        with gr.Tab("Score an audio profile"):
            name = gr.Textbox(label="Profile label", value="Sample feature vector")
            components = []
            with gr.Row():
                for field in BASE_FEATURES[:6]:
                    components.append(gr.Number(label=field, value=float(sample[field])))
            with gr.Row():
                for field in BASE_FEATURES[6:]:
                    components.append(gr.Number(label=field, value=float(sample[field])))
            score = gr.Button("Score popularity class", variant="primary")
            prediction = gr.JSON(label="Model inference")
            fingerprint = gr.Plot(label="Input feature fingerprint")
            score.click(score_profile, [name, *components], [prediction, fingerprint])
        with gr.Tab("Model and evaluation"):
            gr.Markdown(f"Training sample: {len(tracks):,} tracks; holdout: {metrics['n_test']:,}; XGBoost ROC-AUC {metrics['roc_auc']:.3f}; logistic baseline ROC-AUC {metrics['logistic_baseline_roc_auc']:.3f}.")
            importance = gr.Plot(label="Fitted model feature importance")
            demo.load(model_importance_plot, outputs=importance)
        gr.Markdown("A class probability is an association with this dataset's popularity label, not a judgment of musical quality or an actual chart-position guarantee.")
    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="127.0.0.1", server_port=7860, share=False)

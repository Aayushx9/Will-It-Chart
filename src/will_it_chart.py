"""Feature engineering, XGBoost training and inference for Will It Chart?"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report

AUDIO_FEATURES = ["danceability", "energy", "key", "loudness", "mode", "speechiness",
                  "acousticness", "instrumentalness", "liveness", "valence", "tempo"]
MODEL_FEATURES = ["danceability", "energy", "key", "loudness_norm", "mode", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo", "energy_valence",
    "dance_energy_ratio", "acoustic_instrumental", "tempo_bin", "mode_key", "vocal_prominence"]


def make_hit_labels(frame: pd.DataFrame, upper_quantile: float = 0.70,
                    lower_quantile: float = 0.40) -> pd.DataFrame:
    """Reproduce the notebook's top-30% vs bottom-40% popularity target."""
    if "popularity" not in frame:
        raise ValueError("Dataset needs a popularity column")
    if not 0 < lower_quantile < upper_quantile < 1:
        raise ValueError("Expected 0 < lower_quantile < upper_quantile < 1")
    out = frame.copy()
    low, high = out.popularity.quantile([lower_quantile, upper_quantile])
    out["is_hit"] = pd.NA
    out.loc[out.popularity <= low, "is_hit"] = 0
    out.loc[out.popularity >= high, "is_hit"] = 1
    return out.dropna(subset=["is_hit"]).assign(is_hit=lambda d: d.is_hit.astype(int))


def engineer_features(frame: pd.DataFrame, loudness_bounds: tuple[float, float] | None = None) -> pd.DataFrame:
    missing = set(AUDIO_FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing audio features: {', '.join(sorted(missing))}")
    out = frame.dropna(subset=AUDIO_FEATURES).copy()
    low, high = loudness_bounds or (float(out.loudness.min()), float(out.loudness.max()))
    out["loudness_norm"] = (out.loudness - low) / (high - low + 1e-6)
    out["energy_valence"] = out.energy * out.valence
    out["dance_energy_ratio"] = out.danceability / (out.energy + 1e-6)
    out["acoustic_instrumental"] = out.acousticness * out.instrumentalness
    out["tempo_bin"] = pd.cut(out.tempo, bins=[0, 90, 120, 150, 300], labels=[0, 1, 2, 3]).astype(float)
    out["mode_key"] = out["mode"] * out["key"]
    out["vocal_prominence"] = out.speechiness - out.acousticness
    return out


def prepare_training_frame(frame: pd.DataFrame, max_per_class: int = 5000,
                           seed: int = 42) -> pd.DataFrame:
    """Apply the source notebook's popularity quantiles and balanced sample design."""
    labelled = make_hit_labels(frame)
    hits, nonhits = labelled[labelled.is_hit == 1], labelled[labelled.is_hit == 0]
    size = min(len(hits), len(nonhits), max_per_class)
    if size < 2:
        raise ValueError("Not enough songs in both popularity classes")
    return pd.concat([hits.sample(size, random_state=seed),
                      nonhits.sample(size, random_state=seed)], ignore_index=True)


def train_xgboost(frame: pd.DataFrame, target: str = "is_hit", test_size: float = 0.2,
                  seed: int = 42, n_estimators: int = 500):
    """Fit the project's gradient-boosted classifier and return honest holdout metrics."""
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:  # pragma: no cover - optional at import time
        raise ImportError("Install xgboost to train the original Will It Chart model") from exc
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import confusion_matrix, roc_curve
    from sklearn.linear_model import LogisticRegression
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    bounds = (float(frame.loudness.min()), float(frame.loudness.max()))
    prepared = engineer_features(frame, loudness_bounds=bounds)
    missing = set(MODEL_FEATURES + [target]) - set(prepared.columns)
    if missing:
        raise ValueError(f"Missing training columns: {', '.join(sorted(missing))}")
    x_train, x_test, y_train, y_test = train_test_split(
        prepared[MODEL_FEATURES], prepared[target].astype(int), test_size=test_size,
        random_state=seed, stratify=prepared[target].astype(int))
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    model = XGBClassifier(n_estimators=n_estimators, learning_rate=0.05, max_depth=5,
                          min_child_weight=3, subsample=0.8, colsample_bytree=0.8,
                          reg_alpha=0.1, reg_lambda=1.0, scale_pos_weight=1,
                          objective="binary:logistic", eval_metric="auc",
                          random_state=seed, n_jobs=4, verbosity=0)
    model.fit(x_train_scaled, y_train, verbose=False)
    probabilities = model.predict_proba(x_test_scaled)[:, 1]
    linear_baseline = make_pipeline(SimpleImputer(strategy="median"),
                                    LogisticRegression(max_iter=1000, random_state=seed))
    linear_baseline.fit(x_train_scaled, y_train)
    baseline_probabilities = linear_baseline.predict_proba(x_test_scaled)[:, 1]
    report = classification_report(y_test, probabilities >= 0.5, output_dict=True, zero_division=0)
    metrics = {"roc_auc": float(roc_auc_score(y_test, probabilities)),
               "logistic_baseline_roc_auc": float(roc_auc_score(y_test, baseline_probabilities)),
               "logistic_baseline_accuracy": float(((baseline_probabilities >= 0.5) == y_test.to_numpy()).mean()),
               "n_train": int(len(x_train)), "n_test": int(len(x_test)),
               "accuracy": float(((probabilities >= 0.5) == y_test.to_numpy()).mean()),
               "confusion_matrix": confusion_matrix(y_test, probabilities >= 0.5).tolist(),
               "classification_report": report,
               "fpr": roc_curve(y_test, probabilities)[0].tolist(),
               "tpr": roc_curve(y_test, probabilities)[1].tolist()}
    return {"model": model, "scaler": scaler, "loudness_bounds": bounds}, metrics


def predict_hit_probability(model_bundle, song: dict | pd.Series) -> float:
    """Return a model score, not a guarantee of a Billboard or Spotify chart position."""
    row = pd.DataFrame([song])
    loudness_bounds = model_bundle.get("loudness_bounds") if isinstance(model_bundle, dict) else None
    features = engineer_features(row, loudness_bounds=loudness_bounds)
    missing = set(MODEL_FEATURES) - set(features.columns)
    if missing:
        raise ValueError(f"Missing features for inference: {', '.join(sorted(missing))}")
    model = model_bundle["model"] if isinstance(model_bundle, dict) else model_bundle
    scaler = model_bundle.get("scaler") if isinstance(model_bundle, dict) else None
    matrix = features[MODEL_FEATURES]
    if scaler is not None:
        matrix = scaler.transform(matrix)
    return float(model.predict_proba(matrix)[:, 1][0])


def explain_shap(model_bundle, rows: pd.DataFrame, max_rows: int = 64):
    """Optional TreeSHAP values for the XGBoost model and its fitted scaler."""
    try:
        import shap
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install shap to compute Will It Chart feature explanations") from exc
    frame = engineer_features(rows, loudness_bounds=model_bundle.get("loudness_bounds"))
    matrix = model_bundle["scaler"].transform(frame[MODEL_FEATURES])[:max_rows]
    explainer = shap.TreeExplainer(model_bundle["model"])
    return explainer.shap_values(matrix)


def load_huggingface_tracks(limit: int | None = None) -> pd.DataFrame:
    """Acquire the public dataset used by the original notebook (network required)."""
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install datasets to download the Spotify tracks corpus") from exc
    tracks = load_dataset("maharshipandya/spotify-tracks-dataset", split="train").to_pandas()
    return tracks.head(limit) if limit else tracks

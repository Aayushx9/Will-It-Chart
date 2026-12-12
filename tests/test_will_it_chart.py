import pandas as pd
import numpy as np
import pytest

from src.will_it_chart import AUDIO_FEATURES, engineer_features, make_hit_labels, predict_hit_probability


def tracks():
    rows = []
    for i in range(100):
        row = {name: .2 + (i % 10) / 15 for name in AUDIO_FEATURES}
        row.update(loudness=-18 + i / 8, key=i % 12, mode=i % 2,
                   popularity=i, track_name=f"track-{i}")
        rows.append(row)
    return pd.DataFrame(rows)


def test_original_target_keeps_top_and_bottom_and_drops_middle():
    labelled = make_hit_labels(tracks())
    assert set(labelled.is_hit.unique()) == {0, 1}
    assert len(labelled) < 100
    assert labelled[labelled.is_hit == 0].popularity.max() <= 40
    assert labelled[labelled.is_hit == 1].popularity.min() >= 69


def test_feature_engineering_matches_original_interactions():
    features = engineer_features(tracks())
    assert {"energy_valence", "dance_energy_ratio", "acoustic_instrumental",
            "tempo_bin", "mode_key", "vocal_prominence"}.issubset(features.columns)
    assert features.dance_energy_ratio.notna().all()


def test_model_prediction_uses_supplied_fitted_model():
    class Dummy:
        def predict_proba(self, frame):
            assert frame.shape[1] == len(__import__("src.will_it_chart", fromlist=["MODEL_FEATURES"]).MODEL_FEATURES)
            return np.array([[.25, .75]])
    assert predict_hit_probability(Dummy(), tracks().iloc[0].to_dict()) == .75

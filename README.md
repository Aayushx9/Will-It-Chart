# Will It Chart? · Music popularity research

An XGBoost study of how Spotify audio descriptors relate to a catalog popularity label. The source notebook's feature engineering is retained: energy–valence and dance–energy interactions, acoustic–instrumental product, tempo bins, loudness normalization, key/mode interaction, and vocal prominence.

**Project site:** `docs/index.html` (not published yet) · **Existing repository:** [Aayushx9/Will-It-Chart](https://github.com/Aayushx9/Will-It-Chart) · **Colab:** pending update of the existing repository; see `notebooks/demo.ipynb`.

![Held-out ROC curve from the reproducible XGBoost sample run](assets/plots/will-it-chart-roc.png)

## Reproduce

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m src.demo
python -m pytest -q
```

`data/spotify_tracks_sample.csv` is a seeded 6,000-row balanced sample of audio-feature records from the [Hugging Face Spotify tracks dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset). Its repository card identifies a BSD license; see [`data/DATASET-SOURCE.md`](data/DATASET-SOURCE.md). To reload the full source corpus, use `load_huggingface_tracks()` in `src/will_it_chart.py`.

## Results

The checked-in run held out 1,200 records from the 6,000-row sample and obtained ROC-AUC **0.699** and accuracy **0.643**. A median-imputed logistic-regression baseline on the same split reached ROC-AUC **0.610** and accuracy **0.576**. The feature-importance, model-comparison, ROC, and confusion-matrix visuals are regenerated from the Python run. The project target is the source dataset's popularity percentile (top 30% vs bottom 40%; middle observations are excluded), not Billboard chart placement. A score is not a guarantee of streaming popularity or actual chart entry.

## Assets, limitations, credits

The `original-*` images preserve figures from the existing project; current-run plots live under `assets/plots/`. The model is a cross-sectional classifier over a sampled catalog. Popularity changes over time, has platform-specific meaning, and is not a causal measure of musical quality. SHAP explanation code is available as an optional dependency through `explain_shap`; no new SHAP plot is claimed for this refit.

The original notebook is preserved at `notebooks/original-Will_It_Chart.ipynb`. Existing project material identifies Aayush Bharadwaj as author and includes MIT licensing. GitHub Pages setup: [`DEPLOYMENT.md`](DEPLOYMENT.md).

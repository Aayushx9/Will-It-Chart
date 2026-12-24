# Will It Chart?

**How much of a track's popularity can its audio features explain?**

<p align="justify">An XGBoost study that separates higher-popularity from lower-popularity Spotify tracks using audio descriptors and engineered interactions. The answer from the original notebook is "some of it": clearly better than chance, far from dependable.</p>

![V3 showcase](assets/screenshots/v3/hero.png)

*V3 showcase*

## The question

Popularity depends on promotion, artists and timing as well as sound. This project isolates the sound and measures how far it gets. "Hit" is a popularity proxy, **not** commercial success or a chart position.

## Defining a hit

| Class | Popularity | Tracks used |
|---|---|---|
| Hit | 47 or higher | 5,000 |
| Excluded | middle 30% | 0 |
| Non-hit | 26 or lower | 5,000 |

The source is the [Spotify tracks dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset): about 114,000 tracks across 125 genres. The notebook models a balanced 10,000-row subset.

## Method

`11 core audio fields` → `engineered interactions and bins` → `17 features` → `XGBoost` → `8,000 train / 2,000 test`

Engineered features include energy with valence, danceability to energy ratio, acousticness with instrumentalness, tempo bins, mode with key, and vocal prominence.

## Results: original notebook

| Measure | Value |
|---|---|
| Test accuracy | 0.6595 |
| Test ROC-AUC | 0.7301 |
| Five-fold CV ROC-AUC | 0.727 ± 0.005 |

![ROC curve and confusion matrix](assets/screenshots/v3/results.png)

*ROC curve and confusion matrix*

## Explaining the model

The notebook reports XGBoost feature importance and SHAP analysis. Both describe what the model relies on; neither shows that changing a feature would change a song's popularity.

![Feature importance](assets/screenshots/v3/importance.png)

*Feature importance*

![Comparing audio features between hits and non-hits](assets/screenshots/v3/interaction.png)

*Comparing audio features between hits and non-hits*

## Track lookup

The notebook can look up a song **within its loaded dataset**. It does not call the Spotify API. The package app instead scores an audio-feature profile that you enter.

## Repository run (different setup)

The packaged code uses a bundled 6,000-track sample labelled by top 30% against bottom 40%. On 1,200 held-out rows: XGBoost ROC-AUC 0.699, accuracy 0.643; logistic baseline 0.610 and 0.576. Loudness normalisation bounds are computed before the split, a small leakage risk. Keep these separate from the notebook results.

## Technology

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP (optional in the package), Matplotlib, Gradio, pytest.

## Installation and usage

```bash
git clone https://github.com/Aayushx9/Will-It-Chart.git
cd Will-It-Chart
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.demo   # regenerate evaluation outputs
python -m src.app    # feature-profile scorer at http://127.0.0.1:7860
python -m pytest -q
```

## Project structure

```text
src/         will_it_chart.py, demo.py, app.py
tests/       unit tests
notebooks/   original and walkthrough notebooks
data/        track sample and source notes
results/     saved metrics
docs/        GitHub Pages site
```

## Limitations

- Excluding the middle makes the task easier than predicting any new release.
- The balanced classes do not reflect how rare popular tracks are.
- Popularity scores are platform-specific and change over time.

## Future work

- Fit all preprocessing on training rows only.
- Split by artist so one artist cannot appear on both sides.
- Test on later releases and report probability calibration.

## Live showcase

[https://aayushx9.github.io/Will-It-Chart/](https://aayushx9.github.io/Will-It-Chart/)

> As checked on 23 December 2026, this address serves an earlier version of the site, with figures from a different run than the ones headlined here. The screenshots in this README come from the newer V3 showcase, which needs to be deployed.

## License

MIT. See [LICENSE](LICENSE). Datasets and pretrained model weights keep their own terms.

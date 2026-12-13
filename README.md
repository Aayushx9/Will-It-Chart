![Will It Chart? — music analytics and popularity modeling](assets/readme/will-it-chart-banner.svg)

# Will It Chart? · Music Popularity Research

> **Live project site:** [aayushx9.github.io/Will-It-Chart](https://aayushx9.github.io/Will-It-Chart/) · **Repository:** [Aayushx9/Will-It-Chart](https://github.com/Aayushx9/Will-It-Chart)

Will It Chart? tests whether engineered Spotify audio descriptors can distinguish higher- and lower-popularity tracks in a sampled catalog. It predicts a dataset label—not Billboard placement, future streaming success, or musical quality.

![Will It Chart? interactive feature-profile scorer](assets/screenshots/interactive-demo.png)

## Pipeline

![Will It Chart? workflow: catalog labels, audio features, XGBoost, evaluation and explanations](assets/readme/will-it-chart-workflow.svg)

The reusable implementation engineers 17 model features from 11 audio descriptors, including energy–valence, danceability–energy, acousticness–instrumentalness, tempo bins, mode–key, and vocal-prominence signals. It fits XGBoost and a logistic-regression baseline on a stratified holdout; TreeSHAP support is optional.

## Technology stack

Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, optional SHAP, and Gradio; the static site uses HTML, CSS, and vanilla JavaScript.

## Results and evaluation

The checked-in sample contains **6,000 tracks**. On its 1,200-row holdout, the project run reached XGBoost ROC-AUC **0.699** and accuracy **0.643**. Logistic regression on the same split reached ROC-AUC **0.610** and accuracy **0.576**. The target uses the top 30% versus bottom 40% popularity quantiles; the middle is excluded. **Evaluation caveat:** loudness normalization bounds are currently computed before the train/test split, so the holdout includes a small preprocessing-leakage risk; treat these figures as exploratory until preprocessing is fit on training rows only.

![Held-out XGBoost ROC curve](assets/plots/will-it-chart-roc.png)

## Run locally

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m src.demo                 # regenerate evaluation plots
python -m src.app                  # feature-profile scorer at http://127.0.0.1:7860
python -m pytest -q
```

The delivered app scores a user-entered audio-feature profile with the fitted sample model. It does not call Spotify or retrieve arbitrary songs. Dataset-backed search shown in historical notebook material is limited to the dataset loaded by that notebook.

## Notebook and data

- [Reproducible project walkthrough](notebooks/demo.ipynb)
- [Open the notebook in Colab](https://colab.research.google.com/github/Aayushx9/Will-It-Chart/blob/main/notebooks/demo.ipynb)
- [Authored source notebook](notebooks/original-Will_It_Chart.ipynb)
- The feature sample is derived from the [Hugging Face Spotify tracks dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset); see [`data/DATASET-SOURCE.md`](data/DATASET-SOURCE.md) for attribution and license notes.

## Limits and license

Popularity is a platform-specific, time-dependent proxy. The classifier is associational, not causal; evaluation on a sample is not evidence of chart prediction. **Author:** Aayush Bharadwaj. The project retains its repository MIT license. GitHub Pages is a static presentation and does not run the Python model.

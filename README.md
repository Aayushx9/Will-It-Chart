# Will It Chart? — Music Popularity Research

> **Project website: [Will It Chart? on GitHub Pages](https://aayushx9.github.io/Will-It-Chart/)** — verified live (HTTP 200; title matched on 2026-12-12).  
> Repository: [Aayushx9/Will-It-Chart](https://github.com/Aayushx9/Will-It-Chart)

Will It Chart? studies how audio descriptors relate to a Spotify catalog popularity group. It uses engineered interactions and an XGBoost classifier to explore which measurable audio features associate with popularity in the sampled catalog. It predicts neither Billboard placement nor guaranteed chart success.

![Will It Chart? Gradio app with a manually entered audio profile and model output](assets/screenshots/interactive-demo.png)

## Features and workflow

- Reproducible audio-feature dataset sample and popularity-label construction.
- Engineered energy/valence, dance/energy, acoustic/instrumental, tempo, key/mode, and vocal-prominence features.
- Fitted XGBoost model, logistic-regression baseline, holdout metrics, and feature-importance visualization.
- Gradio interface to edit audio-feature values and score a Spotify catalog popularity-class probability.

## Run locally

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m src.demo                 # reproduce plots and holdout results
python -m src.app                  # launch at http://127.0.0.1:7860
python -m pytest -q
```

## Notebook

- Walkthrough: [`notebooks/demo.ipynb`](notebooks/demo.ipynb)
- Authored full reference notebook: [open in Google Colab](https://colab.research.google.com/github/Aayushx9/Will-It-Chart/blob/main/notebooks/original-Will_It_Chart.ipynb)

The local Gradio application runs from `src.app`; a Colab share URL is a temporary interactive-session link, not deployed hosting.

## Results and evaluation

On the checked-in 6,000-row sample, the 1,200-record holdout gave XGBoost ROC-AUC **0.699** and accuracy **0.643**. A median-imputed logistic-regression baseline on the same split reached ROC-AUC **0.610** and accuracy **0.576**. The label contrasts the top 30% and bottom 40% Spotify popularity groups; middle observations are excluded. These results describe a catalog sample and do not establish causality or predict a future chart.

## Data, limitations, credits, and license

The sample derives from the [Hugging Face Spotify tracks dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset); its dataset card identifies BSD licensing. Source details are in [`data/DATASET-SOURCE.md`](data/DATASET-SOURCE.md). Catalog popularity is platform-specific and time-dependent, not a measure of musical quality. The project credits Aayush Bharadwaj and retains the repository's MIT license. GitHub Pages is a static project presentation, not an inference service.

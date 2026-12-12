# Dataset source and sample provenance

The original project uses `maharshipandya/spotify-tracks-dataset` on Hugging Face: <https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset>. The card describes 114,000 Spotify-derived track records with popularity and audio-feature columns; its displayed license is BSD. This repository includes only a **seeded, balanced 6,000-row subset of audio descriptors and popularity labels**, sampled after calculating the 40th/70th percentile cut points on the full source table. Track names and artist names are omitted from the included subset.

The source notebook and `src/will_it_chart.py` can load the full source dataset for a full-data refit. Preserve the dataset creator/source attribution and its license terms when redistributing derived data. Spotify audio features and catalog popularity are platform-defined signals; this project does not use Billboard chart results.

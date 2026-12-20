# Dataset folder

IoT Sentinel uses **CICIoT2023** (Canadian Institute for Cybersecurity, University of New Brunswick).

1. Download from: https://www.unb.ca/cic/datasets/iotdataset-2023.html
2. Use the pre-extracted **CSV** feature files (not the raw PCAPs).
3. Copy one or more `.csv` files into this folder (sub-folders are searched too).
4. Train: `python -m src.train_models --mode quick` (or `--mode full`), or use the _Train models_ panel in the app.

The dataset is not committed to Git and is never replaced by synthetic data.

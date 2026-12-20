# Models folder

Trained artefacts are written here by `python -m src.train_models` (preprocessor, one `.joblib` per algorithm, `metrics.json`). They are generated from the real dataset, so they are git-ignored.
Only load model files you trained yourself: joblib files can execute code when loaded.

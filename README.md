# Oncopepred App

Oncopepred is a Flask web application for exploring anticancer peptide data, calculating sequence features, and predicting whether a peptide is an anticancer peptide (ACP). Predictions use the bundled, pre-trained Keras CNN and its fitted feature scaler; the app does not train a model when it runs.

## Requirements

- Python 3.12
- The packages listed in `requirements.txt`
- The model and data files included in this directory: `acp_model11.keras`, `scaler11.pkl`, and `pepacp(2348).csv`

## Setup and run

Run these commands from this directory (`Oncopepred_app`):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
python app.py
```

Open <http://127.0.0.1:5000>. Stop the development server with `Ctrl+C`. Run `python app.py` from this directory because the app reads the model, scaler, dataset, templates, and static assets using paths relative to its working directory.

On Windows, activate the environment with `.venv\\Scripts\\activate` instead of the `source` command.

## Optional 3D structure support

RDKit is optional and is not included in the base requirements. Install it to enable peptide structure generation and molecular property calculations:

```bash
python -m pip install rdkit
```

Without RDKit, the web app and sequence prediction can still run, but structure prediction will report that RDKit is required.

## Main functions

- Predict ACP or Non-ACP from a sequence containing the 20 standard amino acids.
- Calculate and display amino-acid composition (AAC), dipeptide composition (DPC), physicochemical group (PCP), pharmacophore, and model-extra features.
- Search the included peptide dataset and view peptide details.
- Optionally generate peptide structures and molecular properties when RDKit is installed.

The prediction endpoint accepts JSON containing a `sequence` field at `POST /predict`. The feature calculator is in `CNN_feature.py`; a detailed description of the feature vector and prediction flow is in [docs/FEATURES_AND_PREDICTION.md](docs/FEATURES_AND_PREDICTION.md).

## Configuration

The optional `.env` file supports these settings:

| Variable | Default | Description |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | Address the development server listens on. |
| `PORT` | `5000` | Development server port. |
| `FLASK_DEBUG` | `0` | Enables Flask debug mode when set to `1`, `true`, `yes`, or `on`. Keep disabled outside local development. |

## Key files

| File or directory | Purpose |
| --- | --- |
| `app.py` | Flask routes, model loading, and prediction flow. |
| `CNN_feature.py` | Sequence feature calculations used by the model and feature page. |
| `acp_model11.keras` | Pre-trained CNN model. |
| `scaler11.pkl` | Fitted scaler required to prepare model input. |
| `pepacp(2348).csv` | Peptide data used by search and detail pages. |
| `templates/` | Flask/Jinja HTML templates. |
| `static/` | Images, frontend assets, feature downloads, and generated structure files. |
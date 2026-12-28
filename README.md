# MachinePulse — Predictive Maintenance Analytics

An interactive data science portfolio project for screening industrial sensor records for machine-failure signals. It combines exploratory data analysis, feature engineering, model comparison, a validation-selected alert threshold, a held-out evaluation and a Streamlit dashboard for single or batch records.

This is an educational prototype, **not a certified maintenance system**. The input benchmark is synthetic; the target indicates whether a failure is present for the same record. There is no prediction horizon, machine history or timestamp. The model does not predict remaining useful life, future failures or downtime. A low score is never evidence that a machine is safe.

## Live demo

[Open MachinePulse](https://tharun-machinepulse.onrender.com/) — free-tier hosting; the first model load after inactivity can take a minute or more. Use sample or fictional records only.

## Sustainability alignment

- [SDG 9 — Industry, Innovation and Infrastructure](https://sdgs.un.org/goals/goal9): maintenance-risk screening is an example of analytics to support resilient, resource-efficient production.
- [SDG 12 — Responsible Consumption and Production](https://sdgs.un.org/goals/goal12): better prioritization of maintenance could help prevent unnecessary replacement or material waste.

These are intended use cases, not measured environmental outcomes. Actual impact would require a site-specific pilot, real telemetry and a comparison of waste, downtime and resource use against a baseline.

## Quick start
Python 3.12 recommended.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.model
streamlit run app.py
```

Open the local Streamlit URL displayed by the terminal. The dashboard starts with sample values and batch records; no API keys, external services or login are required. The app can be hosted on a Python web service without additional infrastructure. On Render, use `pip install -r requirements.txt` and `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true`. Use the public demo with synthetic examples only.

## Project structure

```
machinepulse/
├── app.py                 # risk-screening, data analysis and evaluation interface
├── data/ai4i2020.csv.gz     # unmodified official UCI CSV, gzip-compressed
├── data/ATTRIBUTION.md      # source, license, integrity checksum
├── src/model.py            # data validation, features, ordered split, training and inference
├── tests/                 # model regression and Streamlit AppTest
├── metrics.json             # reproducible training-run output
└── requirements.txt
```

## Architecture

```mermaid
flowchart LR
  A[Official synthetic benchmark] --> B[Schema validation and features]
  B --> C[Ordered train / validation / test split]
  C --> D[Model selection and alert threshold]
  D --> E[Held-out evaluation]
  D --> F[Streamlit dashboard]
  G[Sample or CSV records] --> H[Input validation]
  H --> F
  F --> I[Risk score / review flag / range warning]
```

## Dataset and ML workflow

The official [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i), DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), contains 10,000 synthetic industrial records and 339 positives (3.39%). The six input features are product type, air temperature, process temperature, rotation speed, torque and tool wear. The three derived features are temperature difference, estimated mechanical power and the wear-torque interaction. UDI, product serial numbers, the machine-failure target and all five failure-subtype flags are excluded from input features.

1. Validate finite sensor readings and accepted categories. Use an ordered split of the source rows: 7,000 train, 1,500 validation, 1,500 test. Because temperature traces were partly generated using random walks, consecutive-block splitting reduces possible optimistic results caused by random shuffling. It is **not** a true time-series forecast.
2. Fit one-hot encoding and scaling only on the training block.
3. Train balanced logistic regression and balanced random forest classifiers.
4. Choose the model by validation average precision (AP); select the alert threshold by maximum validation F2 (weights recall more than precision). Do not refit on validation or tune on test.
5. Compare the selected model with a prior-only majority classifier on the final test block. Since failures are rare, accuracy alone would be misleading.
6. Produce review flags and a training-range warning. Failure scores are not calibrated probabilities.

## Results

Verified local run with scikit-learn 1.8.0, pandas 2.2.3 and NumPy 2.3.5; the dashboard uses Streamlit 1.69.0:

| Model | Validation AP |
|---|---:|
| Logistic regression | 0.3951 |
| Random forest | 0.8376 |

Random forest was selected at a validation threshold of 0.475.

| Held-out metric | Prior-only baseline | Random forest |
|---|---:|---:|
| Average precision | 0.0193 | 0.7894 |
| ROC AUC | 0.5000 | 0.9709 |
| Balanced accuracy | 50.0% | 86.2% |
| Precision | 0.0% (no alerts) | 100.0% |
| Recall | 0.0% | 72.4% |
| F2 | 0.0000 | 0.7664 |

The model flagged 21 of 29 failures in the test block, missed eight, and raised no false alarms out of 1,471 nonfailure records. The apparently perfect precision is based on only 21 alerts in this synthetic test; **do not generalize it**. The smaller test failure count and changing synthetic feature distributions are key limitations. Production validation would require real site-specific data, equipment-level separation, actual forecasting labels and prospective evaluation.

`metrics.json` includes the SHA-256 of the uncompressed official CSV, all split counts, validation results and untouched held-out confusion matrices. Regenerate it with:

```bash
python -m src.model > metrics.json
python -m unittest discover -s tests -v
```

## Batch CSV

Use the downloadable sample in the dashboard or provide a CSV with these six headers:

```text
Type,Air temperature [K],Process temperature [K],Rotational speed [rpm],Torque [Nm],Tool wear [min]
M,300,310,1500,40,100
```

Uploads are limited to 2 MB and 5,000 records, processed by the Streamlit runtime (when deployed, the uploaded file leaves the browser). Additional columns are ignored and excluded from exports. Do not upload proprietary or personal telemetry to public demo hosting. The results include sensor fields, numerical failure score, review flag, and an outside-training-range indicator.

## Attribution

AI4I 2020 Predictive Maintenance Dataset (2020), UCI Machine Learning Repository, DOI 10.24432/C5HS5C. Data licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The downloaded CSV remains unmodified apart from lossless gzip compression; preprocessing and model outputs are derived. See [data/ATTRIBUTION.md](data/ATTRIBUTION.md).

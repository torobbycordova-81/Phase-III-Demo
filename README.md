# Fatigue Crack Growth Prediction — Final Project

Robert Cordova | MECH 698-06 | December 3, 2026

[Final report](docs/Final_Project_Report.pdf) · [Phase I](presentations/Phase-I.pptx) · [Phase II](presentations/Phase-II.pptx) · [Phase III](presentations/Phase-III.pptx)

Research demonstration only; not a safety-critical design tool. The original fitted model and training script are preserved. The improved ingestion interface does not change the model.

## Setup and use
Use a virtual environment and install `pip install -r requirements.txt`. Run `python -m pytest -q` to execute the 12 interface tests and one actual-model integration test. Only deserialize trusted joblib files.

To reproduce training, run `python phase3_train_final_reduced_model.py` from this directory. This overwrites the local model artifact; preserve a copy first. Training and the actual-model integration test require the separately retained processed dataset `phase3_am2022_metadata_augmented_no_overwrite.csv.gz` in this directory. It is intentionally excluded from this upload package pending redistribution review.

To predict: `python phase3_unseen_data_ingestion.py input.csv --model phase3_reduced_xgb_final_training_pool.joblib --delta-k-unit MPa_sqrt_m --out predictions.csv`. Canonical units: MPa sqrt(m), Celsius, Hz and m/cycle per original homogenization documentation. Log inputs must use canonical units. See the ingestion source and homogenization README for aliases and restrictions.

## Verification
`verification_results.json` records the original saved model metrics and exact agreement with a fresh fit across 215,178 rows. Training uses 165,545 rows and 164 publication keys; the full dataset has 206 publication keys and 908 curves. No training publication keys overlap either holdout. Holdouts were previously inspected, not untouched external validation. `test_results.txt` records the executed tests. The dependency pins describe the verified environment, not independently recovered historical versions.

## Remaining work
Historical analysis scripts are included as recovered; they have not all been rerun and may require additional intermediate files and path changes. The upstream raw data assembly and Phase II notebook remain outstanding. The final report and presentations are included. Verify dataset redistribution rights before publishing. Existing demo: https://github.com/torobbycordova-81/Phase-III-Demo.

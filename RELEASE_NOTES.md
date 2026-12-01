# Reproducibility materials v1.3.0

This release accompanies *Retained-weight evaluation overstates transferable gains from catchment-wise architecture selection in regional LSTM rainfall–runoff models*.

- [Supplementary Table S13](https://github.com/bear-55/lstm-architecture-transfer/blob/v1.3.0/tables/Table_S13.csv) reports the score-injection positive control for catchment-wise architecture selection. The [reproduction script](https://github.com/bear-55/lstm-architecture-transfer/blob/v1.3.0/scripts/reproduce_table_s13.py) reconstructs the table from the archived scores and catchment attributes. Running `python reproduce.py results` also compares the reconstructed table with the published values.
- [Table 1](https://github.com/bear-55/lstm-architecture-transfer/blob/v1.3.0/tables/Table_1.csv) and the [experiment description](https://github.com/bear-55/lstm-architecture-transfer/blob/v1.3.0/README.md#experiment) identify the fitting, selection and evaluation windows for the 107 held-out gauged catchments, the 370 training catchments and the 531 catchments in the external archive.
- The [reproduction guide](https://github.com/bear-55/lstm-architecture-transfer/blob/v1.3.0/REPRODUCING.md) documents the training-cache rebuild from original CAMELS-US inputs and the bounded-NSE sensitivity checks for Supplementary Table S2b.

## Downloads

The tagged source includes the code, catchment splits, score-level inputs and reference tables. The following archives supply the model files, processed data and publication figures.

- [Model checkpoints and daily predictions](https://github.com/bear-55/lstm-architecture-transfer/releases/download/v1.0.0/model-artifacts-v1.0.0.zip)
- [Processed training cache](https://github.com/bear-55/lstm-architecture-transfer/releases/download/v1.0.0/training-cache-v1.0.0.zip)
- [Figures 1–9 and S1–S4](https://github.com/bear-55/lstm-architecture-transfer/releases/download/v1.2.1/publication-figures-v1.2.1.zip)
- [SHA256 checksums for the three archives](https://github.com/bear-55/lstm-architecture-transfer/releases/download/v1.3.0/SHA256SUMS.txt)

Place the three ZIP files in a sibling `release-assets` directory to verify both the source files and the archived downloads.

```bash
python -m pip install -r requirements.txt
python reproduce.py verify --assets ../release-assets
python reproduce.py results
```

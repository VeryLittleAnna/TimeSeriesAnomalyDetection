# Goldrick baseline protocol

Run all commands from the repository root in an environment containing the existing project dependencies.

## Data

The original dataset is Goldrick, Mendeley Data, DOI `10.17632/pdnjz7zz5x.2`.
The public mirror at https://zenodo.org/records/21786646 contains the identical
`100_Batches_IndPenSim.zip`. Its SHA-256 must equal
`bc434c6cf96444fee3c915d434ac84e2a9c6492be4daebcfa4aed9cdff181f00`.

After downloading the ZIP to `data/goldrick_v2/100_Batches_IndPenSim.zip`:

```bash
python prepare_goldrick.py data/goldrick_v2/100_Batches_IndPenSim.zip --extract
```

This verifies the archive, extracts the two published CSV files, repairs the
misaligned metadata header during conversion and creates `process_23.csv` and
`manifest.json`. The ZIP and extracted original CSV files are unchanged.
If the originals are already extracted, omit `--extract` to regenerate the
prepared table without overwriting them.

The 23 model inputs are `Fg, Fs, Fa, Fb, Fc, Fh, Fw, pressure, Removed, Fpaa,
Foil, S, DO2, P, V, Wt, pH, T, Q, CO2outgas, OUR, O2, CER` in this order.
Identifiers, timestamps, labels and control flags are metadata, never model
inputs. Original signs and scales are retained, including negative OUR values.

## Evaluation

Train batches are 1–18, validation 19–22, calibration 23–26, normal test 27–30,
and faulty test 91–100. Validation is reserved and unused by these fixed-parameter
baselines. Partitions cannot overlap. Batches 31–90 are excluded.

A channel StandardScaler is fitted only on original train points. Windows are
causal and remain within batches, with the original Fault_ref at the endpoint.
Raw windows are flattened. The existing 23 statistics per channel are reused;
the resulting 529 statistics are additionally standardized using train windows.

Each config fits one detector on all selected normal training batches. LOF uses
novelty mode. Scores are negative decision_function values without test-dependent
normalization. A shared p99 threshold is obtained from normal calibration scores;
an alert is `score > threshold`.

FAR is measured on separate normal test batches. FDR is recall on positive
Fault_ref points. F1, precision, ROC-AUC and trapezoidal PR-AUC use separate normal
test batches plus the complete faulty test trajectories, retaining zero labels
after interventions. Summary rows cover the pooled test and each fault type.
There is no post-intervention analysis or point adjustment.

The normal test includes a 290-hour batch, beyond the maximum 278-hour training
and 264-hour calibration trajectories. Only four normal test batches and two or
three faulty batches per type are available; overlapping windows are not
independent replications. Ou's published values use different generated batches.

## Commands

List all nine full commands without executing:

```bash
python run_goldrick_batch.py
```

Run small checks only, with two train/calibration/normal-test batches, one faulty
batch per type, stride 10 and 20 IF trees:

```bash
python run_goldrick_batch.py --smoke --execute
```

Full experiments require an explicit command:

```bash
python run_goldrick_batch.py --execute
```

Use the standalone entry point for each config:

```bash
python goldrick_protocol.py configs/goldrick/goldrick_point_if.yaml --smoke
```

Full results go to `results/goldrick_fixed`; small checks go to
`results/goldrick_smoke`. Each run saves its effective config, summary, raw test
and calibration scores, threshold, fitted model and preprocessing, source data
hash and batch split. Full results and smoke results must not be pooled.

TEP and Rieth branches remain unchanged. No autoencoder is loaded by the
standalone Goldrick commands.

The optional `experiment_runner.py` integration requires the existing full
project environment. The current GitHub baseline imports `predictive_tcn.py`
through `v2_utils.py`, although that module is not tracked there. The standalone
Goldrick entry points do not import either module and work without those older
local files. They are the recommended commands for this baseline series.

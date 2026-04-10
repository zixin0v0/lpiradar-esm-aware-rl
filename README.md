# LPI Radar

LPI radar waveform simulation and intelligent power-management strategy toolkit.

## Project Layout

- `src/lpiradar/`: Python package source code
- `tests/`: pytest test suite
- `data/`: datasets (`raw/`, `processed/`)
- `references/`: papers, extracted text, and parameter traceability
- `runs/`: experiment outputs (`models/`, `plots/`, `logs/`, `metrics/`, `datasets/`)
- `docs/`: project docs

## Environment

```bash
conda env create -f environment.yml
conda activate lpi_radar
pip install -e .
```

## Unified CLI

All commands are executed via:

```bash
python -m lpiradar.cli <subcommand>
```

Available subcommands:

- `train-rl`
- `eval-rl`
- `gen-dataset`
- `verify-env`
- `profile-preprocess`
- `test-signals`
- `train-target-recog`
- `eval-target-recog`

Examples:

```bash
python -m lpiradar.cli train-rl --run-name exp_power_v1
python -m lpiradar.cli eval-rl --run-name exp_power_v1 --ckpt best
python -m lpiradar.cli gen-dataset --run-name exp_data_v1 --num-per-class 10
python -m lpiradar.cli train-target-recog --run-name exp_a --num-per-class 4000
python -m lpiradar.cli train-rl --run-name exp_a --target-model-path runs/exp_a/models/target_recognizer.pth
```

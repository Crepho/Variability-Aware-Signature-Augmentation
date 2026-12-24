# Online signature verification with limited enrollment samples via variability-aware feature-space augmentation

Zhaosen Shi, Qiming Hu and Fagen Li

This repository consolidates the MSDS and DeepSignDB (MCYT subset) experiments. A multitask 1D CNN produces 1,024-dimensional embeddings. Auxiliary writers supply within-writer variation for two delta-encoders and Gaussian noise calibration. Each enrolled writer receives an RBF SVM.

**Validation status.** The code has been exercised on synthetic inputs. Full benchmark training and agreement with the manuscript's EERs remain unverified. Two training configurations are provided because the experiment scripts and manuscript differ. See [Protocol notes](PROTOCOL.md) before interpreting results.

## Install and test

Use Python 3.11 or 3.12 in a fresh virtual environment. Run these commands from the repository root. For GPU training, install the appropriate PyTorch build first. CPU execution is supported.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python run.py smoke --dataset msds --device cpu
python run.py smoke --dataset mcyt --profile scripts --device cpu
```

The smoke test generates synthetic trajectories locally and runs one short training epoch per network, a small calibration search and all eight SVM variants. Its results are diagnostic only. See [data access](data/README.md) for both application links, directory conventions and writer splits.

## Train once per dataset

```bash
python run.py train --dataset msds --data data/msds
python run.py train --dataset mcyt --data data/mcyt
```

Each training command fits the CNN and both delta-encoders. It writes training losses, validation accuracies, weights, embeddings and configuration under `runs/<dataset>/<profile>/full/`. Use a new `--out` directory to preserve a previous training run. Keep this directory private. For the alternative settings add `--profile scripts` to every command in the experiment. Use the same output root for all stages.

## Evaluate

The following commands use the saved embeddings and noise bounds recorded in the experiment scripts. Each row is a fresh evaluation. No manuscript EER is used as a prediction or training target.

```bash
# Table 5, eight strategies and four enrollment sizes
python run.py evaluate --dataset msds --methods all --tag table5
python run.py evaluate --dataset mcyt --methods all --repeats 10 --tag table5

# Table 6, baseline plus the hybrid strategy
python run.py evaluate --dataset msds --methods baseline combination --d 2 4 6 8 10 12 14 16 18 20 --tag table6
python run.py evaluate --dataset mcyt --methods baseline combination --d 2 4 6 8 10 12 14 16 18 20 --repeats 10 --tag table6

# Tables 7 and 8, fixed d=20 comparisons at the requested enrollment sizes
python run.py evaluate --dataset msds --r 1 2 3 4 --d 20 --tag fixed20
python run.py evaluate --dataset mcyt --r 1 5 10 --d 20 --repeats 10 --tag fixed20
```

The fixed-d comparisons are a common reference setting. Historical settings for individual rows are discussed in [Protocol notes](PROTOCOL.md). Published third-party comparisons are outside this implementation. For a single default experiment, `python run.py all --dataset msds` trains from scratch and evaluates the hybrid method with the recorded bounds.

## Re-estimate noise bounds

Run after training. This step is computationally expensive. Replace msds with mcyt for the second dataset.

```bash
python run.py calibrate --dataset msds
python run.py evaluate --dataset msds --calibrated --methods all --tag recalibrated
```

Calibration writes `pso.csv` and `intervals.json`. Evaluation writes a CSV and JSON named by `--tag`. Each CSV includes the method, r, d, EER mean and population standard deviation in percentage points, and session EERs nested by repeat. Use a distinct tag to retain each evaluation. See `python run.py --help` for options.

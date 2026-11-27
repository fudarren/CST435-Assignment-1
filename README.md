# CST435 - Sequential and Parallel KNN

This project compares a custom sequential K-Nearest Neighbors (KNN) classifier with a custom Numba-parallel implementation for diabetes prediction. It includes data preparation, reproducible command-line runners, correctness tests, and benchmark support.

## Project structure

```text
datasets/       Raw and prepared diabetes CSV files
notebooks/      Data cleaning and interactive sequential workflow
src/            Sequential and parallel KNN runners
tests/          Correctness and CLI tests
benchmarks/     Benchmarking scripts
results/        Generated prediction files
report/         Assignment report
demo/           Demonstration resources
```

## Setup

Use Python 3.11 or newer from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If the prepared CSV files are not present, run `notebooks/data-cleaning.ipynb`. It creates small, medium, and large 70:30 train/test splits with stratification and `random_state=42`.

## Run the models

The dataset option is `small`, `medium`, or `large` and defaults to `small`. Both runners preprocess numeric and categorical features from the training data, use five neighbors, report accuracy and prediction-only time, and write predictions to `results/`.

Sequential baseline:

```powershell
.\.venv\Scripts\python.exe src/sequential_knn.py --dataset small
```

Parallel KNN:

```powershell
.\.venv\Scripts\python.exe src/parallel_knn.py --dataset small --threads 4 --verify
```

The parallel runner uses a custom Numba `prange` kernel, reports the original sequential baseline, speedup, efficiency, backend, and thread count, and writes `results/parallel_<dataset>_<threads>t_predictions.csv`. Use `--compiled-baseline` for an additional comparison with the same kernel compiled without parallelism. JIT compilation and warm-up are excluded from prediction timing.

Sequential predictions are saved as `results/sequential_predictions.csv`; repeated runs overwrite the same file. Parallel runs overwrite only the matching dataset/thread file.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests cover prediction equality with the sequential model, tie-breaking, floating-point boundary handling, invalid inputs, thread management, timing behavior, CLI options, and output files.

For comparable performance results, run experiments on the same machine and environment, repeat each configuration, and summarize timings consistently (for example, with the median). Verify correctness before collecting repeated timings.

## Experiment Guide

1. Update the local branch and install the requirements.
2. Run the sequential baseline for the selected dataset sizes.
3. Run the parallel model with supported thread counts such as 1, 2, 4, and 8.
4. Use `--verify` at least once for each dataset configuration.
5. Record prediction times, accuracy, thread count, backend, speedup, and efficiency.

The main comparison uses:

```text
speedup    = original sequential prediction time / parallel prediction time
efficiency = speedup / number of threads
```

Keep the optional serial-JIT result from `--compiled-baseline` separate from the main sequential comparison.

# CST435 - Sequential and Parallel KNN

This project compares sequential and parallel K-Nearest Neighbors (KNN) classification using the diabetes prediction dataset. The sequential implementation is available as a notebook, a command-line Python script, and a Windows executable that can be built locally. The parallel script implements its own KNN prediction kernel with Numba and an explicit parallel loop. Formal performance evaluation is planned work.

## Team responsibilities

| Member | Responsibility                      |
| ------ | ----------------------------------- |
| 1      | Research and dataset preparation    |
| 2      | Sequential KNN development          |
| 3      | Parallel KNN development            |
| 4      | Performance evaluation and analysis |

## Project structure

```text
CST435-Assignment-1/
|-- datasets/                      # Raw, cleaned, size-specific, and train/test CSVs
|-- notebooks/
|   |-- data-cleaning.ipynb         # Cleaning, subset creation, and 70:30 exports
|   `-- sequential_knn.ipynb        # Interactive sequential KNN workflow
|-- src/
|   |-- sequential_knn.py          # Custom single-threaded KNN baseline
|   `-- parallel_knn.py            # Custom Numba prange KNN and serial-JIT baseline
|-- tests/
|   `-- test_numba_knn.py           # Correctness, tie-breaking, and thread-control tests
|-- benchmarks/                    # Benchmarking scripts
|-- results/                       # Generated predictions and experimental results
|-- report/                        # Assignment report
|-- demo/                          # Demonstration resources
|-- requirements.txt
`-- README.md
```

## Installation

Run PowerShell commands from the repository root, the folder containing this README. Python 3.12 was used for development.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Dataset preparation

Start Jupyter and open `notebooks/data-cleaning.ipynb`:

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook
```

Run that notebook from its `notebooks/` directory. It loads `datasets/diabetes_prediction_dataset.csv`, cleans the data, exports `diabetes_prediction_cleaned.csv`, and creates small, medium, and large subsets. Each subset is split into 70% training and 30% testing using `train_test_split`, `random_state=42`, and stratification on `diabetes`.

| Dataset | Total rows | Training rows | Test rows |
| ------- | ---------: | ------------: | --------: |
| Small   |      9,999 |         6,999 |     3,000 |
| Medium  |     49,999 |        34,999 |    15,000 |
| Large   |     96,128 |        67,289 |    28,839 |

The small and medium subset sizes are slightly below 10,000 and 50,000 because the existing sampling code rounds each class count down. Train/test counts are rounded to whole records.

The six exported files are:

```text
datasets/diabetes_small_train.csv
datasets/diabetes_small_test.csv
datasets/diabetes_medium_train.csv
datasets/diabetes_medium_test.csv
datasets/diabetes_large_train.csv
datasets/diabetes_large_test.csv
```

Each CSV contains the features and the `diabetes` target: `0` for no diabetes and `1` for diabetes. If these exported files are already available, they can be used directly.

## Sequential KNN

The notebook and script load the prepared train/test files without splitting them again. Numeric features use `StandardScaler`, and categorical features use one-hot encoding. Both transformations are fitted on training data and applied to test data.

Both the notebook and script define their own `KNN` class directly, with custom `fit` and `predict` methods. They do not use `KNeighborsClassifier`.

- `fit` validates and stores the training features and labels.
- `predict` processes one test record at a time, calculates squared Euclidean distances to all training records, selects the five nearest neighbors, and predicts by majority vote.
- Equal distances prefer earlier training rows. Equal vote counts prefer the smallest class label. Squared distances preserve Euclidean neighbor ordering.

NumPy provides array arithmetic. Scikit-learn is used for preprocessing and accuracy calculation. Native numerical threads are limited to one. The runner accepts dataset selection only.

For the interactive workflow, open `notebooks/sequential_knn.ipynb`, set `DATASET_SIZE` to `"small"`, `"medium"`, or `"large"`, and run the cells in order.

Example output for the small dataset (time varies):

```text
Total Predictions made: 3,000
Correct Predictions made: 2,862
Accuracy: 95.40%
Execution time (prediction only): 0.465386 seconds
All predictions saved to: ...\results\sequential_predictions.csv
```

The script exports every test prediction, its actual label, and its row index within the test CSV. Each run overwrites `results/sequential_predictions.csv`. Copy or rename that file before the next run if you need to preserve it.

### How prediction time is measured

The script performs a one-row warm-up prediction, then uses `time.perf_counter()` immediately before and after one `model.predict(X_test)` call on the complete test set. The reported time excludes loading, preprocessing, model fitting, warm-up, accuracy calculation, and CSV export. The notebook currently does not report execution time.

For performance comparisons, use the same machine, dataset files, preprocessing, and KNN settings. Repeat runs and record each prediction time. The runner reports one measurement per invocation.

## Custom Parallel KNN

Install the updated requirements in the same environment used for sequential runs. Numba is the compiler and parallel runtime, not a ready-made KNN classifier. Distance computation, nearest-neighbor selection, voting, and the parallel query loop are written in `src/parallel_knn.py`. Scikit-learn is still used only for the existing preprocessing and accuracy metric.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/sequential_knn.py --dataset small
.\.venv\Scripts\python.exe src/parallel_knn.py --dataset small --threads 4 --verify --compiled-baseline
```

Use the Python executable for your environment if it is not `.venv`. The implementation was tested with Python 3.11.3, NumPy 2.1.3, Numba 0.61.2, and llvmlite 0.44.0. Numba 0.60 cannot import with NumPy 2.1. Install the updated requirement instead of downgrading NumPy. Compatible wheels include the compilation components, so a separate C/C++ compiler is not required.

### Input, output, and options

- `--dataset small|medium|large`: loads the exact same exported CSV pairs as the sequential runner. The default is `small`.
- `--threads N`: selects a positive worker count up to Numba's initialized thread-pool maximum. The default is that maximum. Start with 1, 2, 4, and 8 on a four-core/eight-logical-processor machine.
- `--verify`: checks every label against the teammate's custom sequential `KNN`. Verification runs outside parallel timing and raises an error before export on any mismatch. Full verification can take appreciable time on the large dataset.
- `--compiled-baseline`: additionally times the identical Numba kernel compiled without parallelism, checks output equality, and prints `serial-JIT time / parallel-JIT time`.

The output includes the actual Numba threading backend, requested worker count, prediction count, correct count, accuracy, and prediction execution time. CSV output uses the same three columns as sequential output: `source_row_index`, `actual_diabetes`, and `predicted_diabetes`. Files are named `results/parallel_<dataset>_<threads>t_predictions.csv`, so they do not overwrite `results/sequential_predictions.csv`. A repeated dataset/thread combination overwrites its own parallel CSV.

### Work distribution and synchronization

`ParallelKNN` inherits the original model's validation and training-data storage and reuses the original CSV loader and feature preparation. It does not change the sequential script or notebook. The custom kernel computes squared Euclidean distances, partitions at the kth distance, counts all closer neighbors, then fills remaining places from equal-distance observations in training-row order. Class encoding and the first maximum vote preserve the smallest-label voting tie rule. Fast-math transformations are not enabled.

NumPy and Numba can add squared differences in a different order, producing slightly different distances near the neighbor-selection boundary. The kernel flags ambiguous boundaries using a conservative floating-point error band. Only flagged queries are recalculated with the original custom NumPy `KNN.predict` method before returning their labels. The error band does not round distances or change the voting rules. Both the parallel-JIT and serial-JIT versions use this same check, while well-separated queries remain entirely in the compiled kernel.

The outer query loop uses `prange` and is compiled with `njit(parallel=True)`. Each query reads shared training arrays, allocates its own distance and vote buffers, and writes a separate output element. There are no shared vote counters or concurrent writes to the same prediction. Numba's runtime waits for the parallel region to finish before returning the complete result. Temporary storage grows with the number of workers and training records, not with the entire train-by-test distance matrix.

```mermaid
flowchart TD
   A[Same training and test CSVs] --> B[Shared preprocessing and fit validation]
   B --> C[One-row warm-up: JIT compilation outside timer]
   C --> D[Start prediction timer]
   D --> E[Custom prange loop distributes test rows]
   E --> F[Worker 1: private distances, neighbor selection, votes]
   E --> G[Worker 2: private distances, neighbor selection, votes]
   E --> H[Other workers: independent query rows]
   F --> I[Runtime joins workers and returns predictions]
   G --> I
   H --> I
   I --> R[Recheck flagged queries with the original NumPy calculation]
   R --> J[Stop timer]
   J --> K[Optional comparisons, accuracy, and CSV export]
```

Worker counts use Numba's `set_num_threads`, with the previous count restored on success or failure. BLAS is held at one thread during timed runs to avoid nested numerical parallelism. `OMP_NUM_THREADS` is not the control for the Numba worker count. If `NUMBA_NUM_THREADS` is set before Python starts, it caps the pool size and therefore the values accepted by `--threads`.

Numba selects an available threading backend. The runner prints it rather than assuming it is OpenMP. OpenMP (`omp`) was verified on the development machine. To require OpenMP rather than allow another backend, set the following before launching Python. Initialization will fail if an OpenMP runtime is unavailable:

```powershell
$env:NUMBA_THREADING_LAYER = "omp"
.\.venv\Scripts\python.exe src/parallel_knn.py --dataset medium --threads 4
```

This is a self-written parallel KNN kernel compiled through Numba, not a direct C/C++ `#pragma omp` implementation and not scikit-learn's prebuilt KNN implementation.

### Timing and performance handoff

Both runners perform a one-row warm-up and measure only the full prediction call with `perf_counter`. Numba compilation is triggered by the warm-up and excluded from the reported prediction time, as are loading, preprocessing, fitting, verification, metrics, and export. Startup and compilation still contribute to total command duration.

The timed prediction call includes any ambiguous-query recalculation. This recalculation is sequential and can limit speedup on inputs with many distance ties. It is separate from the optional `--verify` check of the entire test set, which remains outside timing.

Report the teammate's NumPy sequential implementation and the serial-JIT baseline separately. Comparing NumPy sequential time to Numba parallel time includes compilation-related execution improvements as well as parallelism. Use `--compiled-baseline` to isolate multithreading speedup from the same compiled algorithm. For each baseline, compute `speedup = baseline_time / parallel_time` and `efficiency = speedup / threads`, stating the baseline explicitly.

Member 4 should repeat all dataset/thread combinations on the same machine and environment, retain raw measurements, and use a consistent aggregate such as the median. Verify correctness first, then omit `--verify` for repeated timing. `benchmarks/benchmark.py` remains reserved for the evaluation workflow.

### Tests and references

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The standard-library test runner needs no pytest installation. Tests cover label equality, distance and voting ties, near-tied floating-point distances, selective reference checks, duplicate rows, empty queries, array layouts, invalid inputs, worker limits, thread restoration, warm-up timing, and CSV format.

References: [Numba parallel execution](https://numba.readthedocs.io/en/stable/user/parallel.html), [Numba threading layers and worker counts](https://numba.readthedocs.io/en/stable/user/threading-layer.html), and [Numba NumPy support](https://numba.readthedocs.io/en/stable/reference/numpysupported.html).

## Build the Windows executable

```text
sequential_knn.ipynb -> sequential_knn.py -> sequential_knn.exe
```

1. Export the notebook to Python:

   ```powershell
   python -m nbconvert --to python notebooks/sequential_knn.ipynb
   ```

2. Organise the exported script, add dataset selection and prediction timing, and save it as `src/sequential_knn.py`. The repository already includes this prepared script.
3. Package the script using PyInstaller:

   ```powershell
   python -m PyInstaller --clean --onedir --name sequential_knn src/sequential_knn.py
   ```

4. Copy the six training/test CSVs into `dist/sequential_knn/datasets/`. Share the whole `dist/sequential_knn/` folder, including `_internal/`.

Keep the notebook and script implementations consistent, and rebuild the executable whenever the Python script changes. Existing executables must be rebuilt to use the custom KNN implementation.

## Instructions for Handsome Junxian

### Sequential executable

Copy the **entire** `dist/sequential_knn/` folder to the Windows computer used for benchmarking. Keep `sequential_knn.exe`, `_internal/`, and `datasets/` together. Python is not required on that computer.

Open PowerShell in the copied folder and run:

```powershell
.\sequential_knn.exe --dataset small
.\sequential_knn.exe --dataset medium
.\sequential_knn.exe --dataset large
```

Run from this folder because dataset lookup starts at the terminal's working directory. The program creates a `results/` folder for its prediction CSV. Record total predictions, correct predictions, accuracy, and prediction execution time for each dataset and run.

### Parallel setup

Open PowerShell in the project root and pull the latest code from `main`:

```powershell
git switch main
git pull origin main
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Parallel verification and timing

Verify predictions against both sequential implementations:

```powershell
.\.venv\Scripts\python.exe src/parallel_knn.py --dataset small --threads 4 --verify --compiled-baseline
```

Use only thread counts supported by the computer. JIT compilation is excluded from prediction timing.

Benchmark small, medium, and large with supported thread counts of 1, 2, 4, and 8. Example runs:

```powershell
.\.venv\Scripts\python.exe src/parallel_knn.py --dataset small --threads 1 --compiled-baseline
.\.venv\Scripts\python.exe src/parallel_knn.py --dataset small --threads 2 --compiled-baseline
.\.venv\Scripts\python.exe src/parallel_knn.py --dataset small --threads 4 --compiled-baseline
.\.venv\Scripts\python.exe src/parallel_knn.py --dataset small --threads 8 --compiled-baseline
.\.venv\Scripts\python.exe src/parallel_knn.py --dataset medium --threads 4 --compiled-baseline
.\.venv\Scripts\python.exe src/parallel_knn.py --dataset large --threads 4 --compiled-baseline
```

Repeat each configuration and report median prediction times. Record accuracy, thread count, backend, and Python/dependency versions. Run experiments one at a time on the same computer.

Predictions are saved to `results/parallel_<dataset>_<threads>t_predictions.csv` and overwritten on repeat runs. Record console timings separately.

### Sequential comparison in the same environment

Run the original sequential script using the same environment and input CSVs:

```powershell
.\.venv\Scripts\python.exe src/sequential_knn.py --dataset small
.\.venv\Scripts\python.exe src/sequential_knn.py --dataset medium
.\.venv\Scripts\python.exe src/sequential_knn.py --dataset large
```

Report the original NumPy baseline and the serial-JIT baseline from `--compiled-baseline` separately.

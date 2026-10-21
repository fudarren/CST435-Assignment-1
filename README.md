# CST435 - Sequential and Parallel KNN

This project compares sequential and parallel K-Nearest Neighbors (KNN) classification using the diabetes prediction dataset. The sequential implementation is available as a notebook, a command-line Python script, and a Windows executable that can be built locally. The parallel implementation and performance comparison are planned work.

## Team responsibilities

| Member | Responsibility |
| --- | --- |
| 1 | Research and dataset preparation |
| 2 | Sequential KNN development |
| 3 | Parallel KNN development |
| 4 | Performance evaluation and analysis |

## Project structure

```text
CST435-Assignment-1/
|-- datasets/                      # Raw, cleaned, size-specific, and train/test CSVs
|-- notebooks/
|   |-- data-cleaning.ipynb         # Cleaning, subset creation, and 70:30 exports
|   `-- sequential_knn.ipynb        # Interactive sequential KNN workflow
|-- src/
|   `-- sequential_knn.py          # Command-line runner with prediction timing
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
| --- | ---: | ---: | ---: |
| Small | 9,999 | 6,999 | 3,000 |
| Medium | 49,999 | 34,999 | 15,000 |
| Large | 96,128 | 67,289 | 28,839 |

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
- Equal distances prefer earlier training rows; equal vote counts prefer the smallest class label. Squared distances preserve Euclidean neighbor ordering.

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

The script exports every test prediction, its actual label, and its row index within the test CSV. Each run overwrites `results/sequential_predictions.csv`; copy or rename that file before the next run if you need to preserve it.

### How prediction time is measured

The script performs a one-row warm-up prediction, then uses `time.perf_counter()` immediately before and after one `model.predict(X_test)` call on the complete test set. The reported time excludes loading, preprocessing, model fitting, warm-up, accuracy calculation, and CSV export. The notebook currently does not report execution time.

For performance comparisons, use the same machine, dataset files, preprocessing, and KNN settings. Repeat runs and record each prediction time; the runner reports one measurement per invocation.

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

## Instructions for Member 4

Copy the **entire** `dist/sequential_knn/` folder to the Windows computer used for benchmarking. Keep `sequential_knn.exe`, `_internal/`, and `datasets/` together. Python is not required on that computer.

Open PowerShell in the copied folder and run:

```powershell
.\sequential_knn.exe --dataset small
.\sequential_knn.exe --dataset medium
.\sequential_knn.exe --dataset large
```

Run from this folder because dataset lookup starts at the terminal's working directory. The program creates a `results/` folder for its prediction CSV. Record total predictions, correct predictions, accuracy, and prediction execution time for each dataset and run.

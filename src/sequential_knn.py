"""Run sequential KNN on the exported diabetes training and test datasets.

Example: python notebooks/sequential_knn.py --dataset small
Execution time measures prediction only, after a one-row warm-up.
"""

import argparse
import os
from pathlib import Path
from time import perf_counter

# Avoid Joblib's physical-core detection for this sequential implementation.
os.environ["LOKY_MAX_CPU_COUNT"] = "1"

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


TARGET_COLUMN = "diabetes"
N_NEIGHBORS = 5


def parse_arguments():
    """Choose which exported dataset pair to use."""
    parser = argparse.ArgumentParser(description="Run sequential KNN prediction.")
    parser.add_argument(
        "--dataset",
        choices=["small", "medium", "large"],
        default="small",
        help="Dataset size to load (default: small).",
    )
    return parser.parse_args()


def load_datasets(dataset_size):
    """Load CSVs from the current folder or a parent containing datasets/."""
    train_filename = f"diabetes_{dataset_size}_train.csv"
    test_filename = f"diabetes_{dataset_size}_test.csv"
    project_root = next(
        (folder for folder in [Path.cwd(), *Path.cwd().parents]
         if (folder / "datasets" / train_filename).is_file()),
        None,
    )
    if project_root is None:
        raise FileNotFoundError(
            "Cannot locate training CSV. Run from the project folder or the "
            "executable folder containing datasets/."
        )

    train_data = pd.read_csv(project_root / "datasets" / train_filename)
    test_data = pd.read_csv(project_root / "datasets" / test_filename)
    return project_root, train_data, test_data


def prepare_features(train_data, test_data):
    """Separate labels and fit scaling/encoding on training features only."""
    X_train = train_data.drop(columns=TARGET_COLUMN)
    y_train = train_data[TARGET_COLUMN]
    X_test = test_data.drop(columns=TARGET_COLUMN)
    y_test = test_data[TARGET_COLUMN]

    if set(X_train.columns) != set(X_test.columns):
        raise ValueError("Training and test datasets must contain the same feature columns.")
    X_test = X_test[X_train.columns]

    numeric_columns = X_train.select_dtypes(include="number").columns.tolist()
    categorical_columns = X_train.select_dtypes(exclude="number").columns.tolist()
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), numeric_columns),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_columns,
        ),
    ])
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test


def train_model(X_train, y_train):
    """Train KNN with five neighbors and a single worker."""
    model = KNeighborsClassifier(
        n_neighbors=N_NEIGHBORS,
        algorithm="brute",
        metric="euclidean",
        weights="uniform",
        n_jobs=1,
    )
    with threadpool_limits(limits=1):
        model.fit(X_train, y_train)
    return model


def predict_and_time(model, X_test):
    """Measure one full test-set prediction, excluding warm-up."""
    with threadpool_limits(limits=1):
        model.predict(X_test[:1])
        start = perf_counter()
        predictions = model.predict(X_test)
        execution_time = perf_counter() - start
    return predictions, execution_time


def report_results(project_root, y_test, predictions, execution_time):
    """Print accuracy and prediction time, then export all predictions."""
    actual_labels = y_test.to_numpy()
    correct_predictions = int((actual_labels == predictions).sum())
    accuracy = accuracy_score(y_test, predictions)
    print(f"Total Predictions made: {len(predictions):,}")
    print(f"Correct Predictions made: {correct_predictions:,}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Execution time (prediction only): {execution_time:.6f} seconds")

    results = pd.DataFrame({
        "source_row_index": y_test.index,
        "actual_diabetes": actual_labels,
        "predicted_diabetes": predictions,
    })
    output_path = project_root / "results" / "sequential_predictions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    print("All predictions saved to:", output_path)


def main():
    args = parse_arguments()
    project_root, train_data, test_data = load_datasets(args.dataset)
    X_train, X_test, y_train, y_test = prepare_features(train_data, test_data)
    model = train_model(X_train, y_train)
    predictions, execution_time = predict_and_time(model, X_test)
    report_results(project_root, y_test, predictions, execution_time)


if __name__ == "__main__":
    main()

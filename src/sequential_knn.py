"""Run sequential KNN on the exported diabetes training and test datasets.

Example: python src/sequential_knn.py --dataset small
Execution time measures prediction only, after a one-row warm-up.
"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


TARGET_COLUMN = "diabetes"
N_NEIGHBORS = 5


class KNN:
    """Brute-force Euclidean KNN with uniform majority voting.

    Equal distances prefer the earlier training row. Equal vote counts prefer
    the smallest class label. Squared Euclidean distance avoids an unnecessary
    square root and gives exactly the same neighbor ordering.
    """

    def __init__(self, n_neighbors=5):
        if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, (int, np.integer)):
            raise ValueError("n_neighbors must be a positive integer.")
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be a positive integer.")
        self.n_neighbors = n_neighbors

    @staticmethod
    def _validate_features(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] == 0:
            raise ValueError("Features must be a 2D array with at least one column.")
        if not np.isfinite(X).all():
            raise ValueError("Features must contain only finite numbers.")
        return X

    def fit(self, X, y):
        """Validate and retain training observations; KNN learns no weights."""
        X = self._validate_features(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("Provide one label per training row.")
        if len(X) < self.n_neighbors:
            raise ValueError("n_neighbors cannot exceed the number of training rows.")
        classes, encoded_labels = np.unique(y, return_inverse=True)
        self.X_train_ = X.copy()
        self.classes_ = classes
        self.encoded_labels_ = encoded_labels
        return self

    def predict(self, X):
        """Compute neighbors and votes sequentially, one test row at a time."""
        if not hasattr(self, "X_train_"):
            raise RuntimeError("Call fit before predict.")
        X = self._validate_features(X)
        if X.shape[1] != self.X_train_.shape[1]:
            raise ValueError("Training and test feature counts must match.")

        predictions = np.empty(len(X), dtype=self.classes_.dtype)
        for row_index, sample in enumerate(X):
            differences = self.X_train_ - sample
            squared_distances = np.einsum("ij,ij->i", differences, differences)

            # Find the kth distance without sorting every training observation.
            cutoff = np.partition(squared_distances, self.n_neighbors - 1)[self.n_neighbors - 1]
            closer = np.flatnonzero(squared_distances < cutoff)
            tied = np.flatnonzero(squared_distances == cutoff)
            remaining = self.n_neighbors - len(closer)
            neighbors = np.concatenate((closer, tied[:remaining]))

            votes = np.bincount(
                self.encoded_labels_[neighbors], minlength=len(self.classes_)
            )
            predictions[row_index] = self.classes_[np.argmax(votes)]
        return predictions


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
    """Store training observations in the custom five-neighbor model."""
    model = KNN(n_neighbors=N_NEIGHBORS)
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

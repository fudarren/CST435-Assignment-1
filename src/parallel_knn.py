"""Run custom Numba-parallel KNN on the existing exported train/test pairs.

Example: python src/parallel_knn.py --dataset small --threads 4 --verify
Speedup and efficiency use the original sequential KNN prediction time.
JIT compilation and one-row warm-up are excluded from prediction timing.
"""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
from numba import config, get_num_threads, njit, prange, set_num_threads, threading_layer
from sklearn.metrics import accuracy_score
from threadpoolctl import threadpool_limits

from sequential_knn import (
    KNN,
    N_NEIGHBORS,
    load_datasets,
    predict_and_time as predict_sequential_and_time,
    prepare_features,
    train_model,
)


@njit
def _predict_one(X_train, encoded_labels, sample, n_neighbors, n_classes):
    """Compute votes and flag boundaries sensitive to floating-point reduction.

    A conservative rounding-error band identifies queries that need the
    original NumPy calculation before their final label is selected.
    """
    squared_distances = np.empty(len(X_train), dtype=np.float64)
    for train_index in range(len(X_train)):
        distance = 0.0
        for feature_index in range(X_train.shape[1]):
            difference = X_train[train_index, feature_index] - sample[feature_index]
            distance += difference * difference
        squared_distances[train_index] = distance

    cutoff = np.partition(squared_distances, n_neighbors - 1)[n_neighbors - 1]
    tolerance = (
        8.0 * np.finfo(np.float64).eps * X_train.shape[1]
        * max(cutoff, np.finfo(np.float64).tiny)
    )
    votes = np.zeros(n_classes, dtype=np.int64)
    closer_count = 0
    possible_neighbors = 0
    for train_index in range(len(X_train)):
        if squared_distances[train_index] < cutoff:
            votes[encoded_labels[train_index]] += 1
            closer_count += 1
        if squared_distances[train_index] <= cutoff + tolerance:
            possible_neighbors += 1
    remaining = n_neighbors - closer_count
    for train_index in range(len(X_train)):
        if remaining == 0:
            break
        if squared_distances[train_index] == cutoff:
            votes[encoded_labels[train_index]] += 1
            remaining -= 1
    needs_reference = not np.isfinite(cutoff) or possible_neighbors > n_neighbors
    return np.argmax(votes), needs_reference


def _predict_rows(X_train, encoded_labels, X_test, n_neighbors, n_classes):
    """Give each independent query its own distance and vote buffers."""
    predictions = np.empty(len(X_test), dtype=np.int64)
    needs_reference = np.empty(len(X_test), dtype=np.bool_)
    for row_index in prange(len(X_test)):
        predictions[row_index], needs_reference[row_index] = _predict_one(
            X_train, encoded_labels, X_test[row_index], n_neighbors, n_classes
        )
    return predictions, needs_reference


_predict_parallel = njit(parallel=True)(_predict_rows)
_predict_serial = njit(_predict_rows)


def validate_thread_count(value):
    """Reject invalid counts and requests above Numba's initialized pool size."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("Thread count must be a positive integer.")
    if not 1 <= value <= config.NUMBA_NUM_THREADS:
        raise ValueError(f"Thread count must be between 1 and {config.NUMBA_NUM_THREADS}.")
    return int(value)


class ParallelKNN(KNN):
    """Reuse sequential validation and fit, but execute our own JIT query loop."""

    def __init__(self, n_neighbors=N_NEIGHBORS, n_threads=None):
        super().__init__(n_neighbors=n_neighbors)
        self.n_threads = validate_thread_count(
            config.NUMBA_NUM_THREADS if n_threads is None else n_threads
        )

    def _predict(self, X, parallel):
        if not hasattr(self, "X_train_"):
            raise RuntimeError("Call fit before predict.")
        X = self._validate_features(X)
        if X.shape[1] != self.X_train_.shape[1]:
            raise ValueError("Training and test feature counts must match.")

        arguments = (
            self.X_train_, self.encoded_labels_, X, self.n_neighbors, len(self.classes_)
        )
        if parallel:
            previous_threads = get_num_threads()
            try:
                set_num_threads(self.n_threads)
                encoded_predictions, needs_reference = _predict_parallel(*arguments)
            finally:
                set_num_threads(previous_threads)
        else:
            encoded_predictions, needs_reference = _predict_serial(*arguments)
        predictions = self.classes_[encoded_predictions]
        if np.any(needs_reference):
            predictions[needs_reference] = super().predict(X[needs_reference])
        return predictions

    def predict(self, X):
        """Distribute test rows using a compiled prange loop."""
        return self._predict(X, parallel=True)

    def predict_serial(self, X):
        """Run the identical compiled kernel without a parallel loop."""
        return self._predict(X, parallel=False)


def parse_arguments(argv=None):
    """Choose a dataset, a thread count, and optional comparison checks."""
    parser = argparse.ArgumentParser(description="Run custom Numba-parallel KNN prediction.")
    parser.add_argument("--dataset", choices=["small", "medium", "large"], default="small")
    parser.add_argument(
        "--threads", type=int, default=config.NUMBA_NUM_THREADS,
        help=f"Numba worker count, from 1 to {config.NUMBA_NUM_THREADS} (default: maximum).",
    )
    parser.add_argument(
        "--verify", action="store_true",
        help="Compare every output with the original custom sequential KNN outside timing.",
    )
    parser.add_argument(
        "--compiled-baseline", action="store_true",
        help="Also time the same JIT kernel without parallelism to isolate thread speedup.",
    )
    args = parser.parse_args(argv)
    try:
        validate_thread_count(args.threads)
    except ValueError as error:
        parser.error(str(error))
    return args


def predict_and_time(model, X_test, compiled_serial=False):
    """Exclude compilation and warm-up from one complete prediction call."""
    predict = model.predict_serial if compiled_serial else model.predict
    with threadpool_limits(limits=1, user_api="blas"):
        predict(X_test[:1])
        start = perf_counter()
        predictions = predict(X_test)
        execution_time = perf_counter() - start
    return predictions, execution_time


def report_results(project_root, y_test, predictions, execution_time, dataset_size, n_threads):
    """Print metrics and export predictions without replacing sequential output."""
    actual_labels = y_test.to_numpy()
    print(f"Parallel backend: custom Numba prange ({threading_layer()})")
    print(f"Dataset: {dataset_size}")
    print(f"Numba threads: {n_threads}")
    print(f"Total Predictions made: {len(predictions):,}")
    print(f"Correct Predictions made: {int((actual_labels == predictions).sum()):,}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")
    print(f"Execution time (prediction only): {execution_time:.6f} seconds")
    output_path = project_root / "results" / f"parallel_{dataset_size}_{n_threads}t_predictions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "source_row_index": y_test.index,
        "actual_diabetes": actual_labels,
        "predicted_diabetes": predictions,
    }).to_csv(output_path, index=False)
    print("All predictions saved to:", output_path)


def main():
    args = parse_arguments()
    project_root, train_data, test_data = load_datasets(args.dataset)
    X_train, X_test, y_train, y_test = prepare_features(train_data, test_data)
    sequential_model = train_model(X_train, y_train)
    reference, sequential_time = predict_sequential_and_time(sequential_model, X_test)
    model = ParallelKNN(n_threads=args.threads).fit(X_train, y_train)
    predictions, execution_time = predict_and_time(model, X_test)
    if args.verify:
        if not np.array_equal(predictions, reference):
            mismatches = np.count_nonzero(predictions != reference)
            raise RuntimeError(f"Parallel predictions differ from sequential on {mismatches} rows.")
        print("Sequential prediction check: PASS (all predictions identical)")
    print(f"Original sequential prediction time: {sequential_time:.6f} seconds")
    if execution_time > 0:
        speedup = sequential_time / execution_time
        print(f"Speedup (original sequential / parallel): {speedup:.3f}x")
        print(f"Efficiency (speedup / threads): {speedup / args.threads:.2%}")
    else:
        print("Speedup (original sequential / parallel): N/A (parallel prediction time is zero)")
        print("Efficiency (speedup / threads): N/A")
    if args.compiled_baseline:
        serial_predictions, serial_time = predict_and_time(model, X_test, compiled_serial=True)
        if not np.array_equal(predictions, serial_predictions):
            raise RuntimeError("Parallel predictions differ from the serial-JIT kernel.")
        print(f"Serial-JIT prediction time: {serial_time:.6f} seconds")
        if execution_time > 0:
            print(f"Thread-only speedup (serial-JIT / parallel-JIT): {serial_time / execution_time:.3f}x")
    report_results(
        project_root, y_test, predictions, execution_time, args.dataset, args.threads
    )


if __name__ == "__main__":
    main()
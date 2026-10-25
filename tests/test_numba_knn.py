"""Correctness checks for the custom sequential and Numba-parallel KNN."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from numba import config, get_num_threads


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import parallel_knn
from sequential_knn import KNN


class NumbaKNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        generator = np.random.default_rng(42)
        cls.features = generator.normal(size=(127, 13))
        cls.queries = generator.normal(size=(37, 13))
        cls.labels = generator.integers(0, 3, size=127)
        cls.reference = KNN().fit(cls.features, cls.labels).predict(cls.queries)
        cls.model = parallel_knn.ParallelKNN(n_threads=1).fit(cls.features, cls.labels)
        cls.model.predict(cls.queries[:1])
        cls.model.predict_serial(cls.queries[:1])

    def test_matches_sequential_and_serial_jit_at_multiple_thread_counts(self):
        for count in [1, 2, 4, 8]:
            if count > config.NUMBA_NUM_THREADS:
                continue
            with self.subTest(threads=count):
                model = parallel_knn.ParallelKNN(n_threads=count).fit(self.features, self.labels)
                observed_threads = []
                original_kernel = parallel_knn._predict_parallel

                def checked_kernel(*arguments):
                    observed_threads.append(get_num_threads())
                    return original_kernel(*arguments)

                with patch.object(parallel_knn, "_predict_parallel", side_effect=checked_kernel):
                    np.testing.assert_array_equal(model.predict(self.queries), self.reference)
                self.assertEqual(observed_threads, [count])
                np.testing.assert_array_equal(model.predict_serial(self.queries), self.reference)

    def test_near_tied_distances_match_numpy_rounding(self):
        features = np.full((6, 13), 1e-8)
        features[:4] = 0.0
        features[4, 0] = 1.0
        features[5, 4] = 1.0
        labels = np.array([0, 0, 1, 1, 0, 1])
        queries = np.zeros((1, 13))
        expected = KNN().fit(features, labels).predict(queries)
        for count in [1, min(4, config.NUMBA_NUM_THREADS)]:
            with self.subTest(threads=count):
                model = parallel_knn.ParallelKNN(n_threads=count).fit(features, labels)
                np.testing.assert_array_equal(model.predict(queries), expected)
                np.testing.assert_array_equal(model.predict_serial(queries), expected)

    def test_reference_rechecks_only_ambiguous_rows(self):
        features = np.full((6, 13), 1e-8)
        features[:4] = 0.0
        features[4, 0] = 1.0
        features[5, 4] = 1.0
        labels = np.array([0, 0, 1, 1, 0, 1])
        queries = np.vstack([np.zeros((1, 13)), features[4:5]])
        expected = KNN().fit(features, labels).predict(queries)
        model = parallel_knn.ParallelKNN(n_threads=1).fit(features, labels)
        for predict in [model.predict, model.predict_serial]:
            with self.subTest(method=predict.__name__):
                with patch.object(KNN, "predict", autospec=True, side_effect=KNN.predict) as reference:
                    np.testing.assert_array_equal(predict(queries), expected)
                self.assertEqual(reference.call_count, 1)
                np.testing.assert_array_equal(reference.call_args.args[1], queries[:1])

    def test_reference_is_not_used_for_well_separated_neighbors(self):
        with patch.object(KNN, "predict", side_effect=AssertionError("Unexpected reference call")):
            np.testing.assert_array_equal(self.model.predict(self.queries), self.reference)
            np.testing.assert_array_equal(self.model.predict_serial(self.queries), self.reference)

    def test_equal_distances_prefer_earlier_training_row(self):
        features = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        labels = np.array([9, 3, 3, 3])
        queries = np.array([[0., 0.]])
        for count in [1, min(4, config.NUMBA_NUM_THREADS)]:
            with self.subTest(threads=count):
                model = parallel_knn.ParallelKNN(n_neighbors=1, n_threads=count).fit(features, labels)
                np.testing.assert_array_equal(model.predict(queries), [9])
                np.testing.assert_array_equal(model.predict_serial(queries), [9])
                model.fit(features[::-1], labels[::-1])
                np.testing.assert_array_equal(model.predict(queries), [3])

    def test_vote_ties_prefer_smallest_string_class(self):
        features = np.zeros((5, 2))
        labels = np.array(["zebra", "apple", "zebra", "apple", "zebra"])
        queries = np.zeros((3, 2))
        model = parallel_knn.ParallelKNN(n_neighbors=4, n_threads=1).fit(features, labels)
        expected = KNN(n_neighbors=4).fit(features, labels).predict(queries)
        np.testing.assert_array_equal(expected, ["apple", "apple", "apple"])
        np.testing.assert_array_equal(model.predict(queries), expected)
        np.testing.assert_array_equal(model.predict_serial(queries), expected)

    def test_duplicate_rows_and_all_training_rows_as_neighbors(self):
        features = np.array([[0.], [0.], [1.], [1.], [2.]])
        labels = np.array([-2, 7, 7, -2, 7])
        queries = np.array([[0.], [1.], [1.5]])
        for neighbors in [1, 3, len(features)]:
            with self.subTest(neighbors=neighbors):
                expected = KNN(neighbors).fit(features, labels).predict(queries)
                model = parallel_knn.ParallelKNN(neighbors, n_threads=1).fit(features, labels)
                np.testing.assert_array_equal(model.predict(queries), expected)

    def test_fortran_order_and_noncontiguous_inputs(self):
        for features, queries in [
            (np.asfortranarray(self.features), np.asfortranarray(self.queries)),
            (self.features[:, ::2], self.queries[:, ::2]),
        ]:
            expected = KNN().fit(features, self.labels).predict(queries)
            model = parallel_knn.ParallelKNN(n_threads=1).fit(features, self.labels)
            np.testing.assert_array_equal(model.predict(queries), expected)

    def test_empty_test_set_preserves_label_dtype(self):
        queries = np.empty((0, self.features.shape[1]))
        for result in [self.model.predict(queries), self.model.predict_serial(queries)]:
            self.assertEqual(result.shape, (0,))
            self.assertEqual(result.dtype, self.labels.dtype)

    def test_predict_requires_fit(self):
        model = parallel_knn.ParallelKNN(n_threads=1)
        with self.assertRaisesRegex(RuntimeError, "Call fit"):
            model.predict(self.queries)

    def test_prediction_rejects_invalid_features(self):
        for queries in [np.array([1., 2.]), np.zeros((1, 2)),
                        np.full((1, 13), np.nan), np.full((1, 13), np.inf)]:
            with self.subTest(shape=queries.shape), self.assertRaises(ValueError):
                self.model.predict(queries)

    def test_invalid_neighbor_counts_and_training_labels(self):
        for neighbors in [True, 0, -1, 2.5]:
            with self.subTest(neighbors=neighbors), self.assertRaises(ValueError):
                parallel_knn.ParallelKNN(n_neighbors=neighbors, n_threads=1)
        for labels in [self.labels[:-1], self.labels.reshape(-1, 1)]:
            with self.subTest(shape=labels.shape), self.assertRaises(ValueError):
                parallel_knn.ParallelKNN(n_threads=1).fit(self.features, labels)
        with self.assertRaises(ValueError):
            parallel_knn.ParallelKNN(n_neighbors=128, n_threads=1).fit(self.features, self.labels)

    def test_invalid_thread_counts(self):
        for count in [True, 0, -1, 2.5, config.NUMBA_NUM_THREADS + 1]:
            with self.subTest(threads=count), self.assertRaises(ValueError):
                parallel_knn.ParallelKNN(n_threads=count)

    def test_thread_count_is_restored_on_success_and_failure(self):
        before = get_num_threads()
        self.model.predict(self.queries)
        self.assertEqual(get_num_threads(), before)
        with patch.object(parallel_knn, "_predict_parallel", side_effect=RuntimeError("kernel failed")):
            with self.assertRaisesRegex(RuntimeError, "kernel failed"):
                self.model.predict(self.queries)
        self.assertEqual(get_num_threads(), before)

    def test_cli_accepts_comparison_options(self):
        args = parallel_knn.parse_arguments([
            "--dataset", "medium", "--threads", "1", "--verify", "--compiled-baseline"
        ])
        self.assertEqual(args.dataset, "medium")
        self.assertEqual(args.threads, 1)
        self.assertTrue(args.verify)
        self.assertTrue(args.compiled_baseline)

    def test_cli_rejects_invalid_threads(self):
        for value in ["0", "-1", "four", "2.5", str(config.NUMBA_NUM_THREADS + 1)]:
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    parallel_knn.parse_arguments(["--threads", value])
                self.assertEqual(error.exception.code, 2)

    def test_timing_warms_up_before_measuring(self):
        with patch.object(self.model, "predict", side_effect=[None, self.reference]) as predict:
            with patch.object(parallel_knn, "perf_counter", side_effect=[10., 12.5]):
                predictions, seconds = parallel_knn.predict_and_time(self.model, self.queries)
        self.assertIs(predictions, self.reference)
        self.assertEqual(seconds, 2.5)
        self.assertEqual(predict.call_count, 2)
        self.assertEqual(predict.call_args_list[0].args[0].shape[0], 1)
        self.assertEqual(predict.call_args_list[1].args[0].shape[0], len(self.queries))

    def test_export_matches_sequential_schema_and_preserves_its_output(self):
        labels = pd.Series([0, 1, 1], index=[2, 4, 8])
        predictions = np.array([0, 1, 0])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                parallel_knn.report_results(root, labels, predictions, 0.123456, "small", 1)
            exported = pd.read_csv(root / "results" / "parallel_small_1t_predictions.csv")
            self.assertEqual(exported.columns.tolist(), [
                "source_row_index", "actual_diabetes", "predicted_diabetes"
            ])
            self.assertEqual(exported["source_row_index"].tolist(), [2, 4, 8])
            self.assertEqual(exported["predicted_diabetes"].tolist(), [0, 1, 0])
            self.assertIn("Correct Predictions made: 2", output.getvalue())
            self.assertIn("0.123456 seconds", output.getvalue())
            self.assertFalse((root / "results" / "sequential_predictions.csv").exists())


class ParallelRunnerTests(unittest.TestCase):
    def setUp(self):
        self.arguments = parallel_knn.parse_arguments([
            "--threads", str(min(4, config.NUMBA_NUM_THREADS))
        ])
        self.features = np.zeros((5, 1))
        self.queries = np.zeros((2, 1))
        self.labels = np.array([0, 0, 1, 1, 1])
        self.predictions = np.array([0, 1])
        self.targets = pd.Series(self.predictions)
        self.root = Path("unused-project-root")
        self.mocks = {
            "parse_arguments": Mock(return_value=self.arguments),
            "load_datasets": Mock(return_value=(self.root, None, None)),
            "prepare_features": Mock(return_value=(
                self.features, self.queries, self.labels, self.targets
            )),
            "train_model": Mock(),
            "ParallelKNN": Mock(),
            "predict_sequential_and_time": Mock(return_value=(self.predictions, 8.0)),
            "predict_and_time": Mock(return_value=(self.predictions, 2.0)),
            "report_results": Mock(),
        }
        self.output = io.StringIO()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.multiple(parallel_knn, **self.mocks))
        stack.enter_context(contextlib.redirect_stdout(self.output))

    def test_default_run_reports_original_sequential_speedup_and_efficiency(self):
        parallel_knn.main()
        self.mocks["train_model"].assert_called_once_with(self.features, self.labels)
        self.mocks["predict_sequential_and_time"].assert_called_once_with(
            self.mocks["train_model"].return_value, self.queries
        )
        self.mocks["predict_and_time"].assert_called_once_with(
            self.mocks["ParallelKNN"].return_value.fit.return_value, self.queries
        )
        output = self.output.getvalue()
        self.assertIn("Original sequential prediction time: 8.000000 seconds", output)
        self.assertIn("Speedup (original sequential / parallel): 4.000x", output)
        efficiency = 4.0 / self.arguments.threads
        self.assertIn(f"Efficiency (speedup / threads): {efficiency:.2%}", output)
        self.assertNotIn("Serial-JIT prediction time", output)
        self.mocks["report_results"].assert_called_once_with(
            self.root, self.targets, self.predictions, 2.0, "small", self.arguments.threads
        )

    def test_verification_reuses_the_original_sequential_measurement(self):
        self.arguments.verify = True
        parallel_knn.main()
        self.mocks["predict_sequential_and_time"].assert_called_once()
        self.assertIn("Sequential prediction check: PASS", self.output.getvalue())

    def test_verification_mismatch_stops_before_export(self):
        self.arguments.verify = True
        self.mocks["predict_and_time"].return_value = (np.array([1, 1]), 2.0)
        with self.assertRaisesRegex(RuntimeError, "differ from sequential on 1 rows"):
            parallel_knn.main()
        self.mocks["report_results"].assert_not_called()

    def test_serial_jit_is_reported_separately_from_the_original_baseline(self):
        self.arguments.compiled_baseline = True
        self.mocks["predict_and_time"].side_effect = [
            (self.predictions, 2.0), (self.predictions, 4.0)
        ]
        parallel_knn.main()
        self.mocks["predict_sequential_and_time"].assert_called_once()
        self.assertEqual(self.mocks["predict_and_time"].call_count, 2)
        self.assertTrue(self.mocks["predict_and_time"].call_args.kwargs["compiled_serial"])
        output = self.output.getvalue()
        self.assertIn("Speedup (original sequential / parallel): 4.000x", output)
        self.assertIn("Serial-JIT prediction time: 4.000000 seconds", output)
        self.assertIn("Thread-only speedup (serial-JIT / parallel-JIT): 2.000x", output)

    def test_serial_jit_mismatch_stops_before_export(self):
        self.arguments.compiled_baseline = True
        self.mocks["predict_and_time"].side_effect = [
            (self.predictions, 2.0), (np.array([1, 1]), 4.0)
        ]
        with self.assertRaisesRegex(RuntimeError, "differ from the serial-JIT kernel"):
            parallel_knn.main()
        self.mocks["report_results"].assert_not_called()

    def test_zero_parallel_time_reports_unavailable_ratios(self):
        self.mocks["predict_and_time"].return_value = (self.predictions, 0.0)
        parallel_knn.main()
        output = self.output.getvalue()
        self.assertIn("Original sequential prediction time: 8.000000 seconds", output)
        self.assertIn("Speedup (original sequential / parallel): N/A", output)
        self.assertIn("Efficiency (speedup / threads): N/A", output)
        self.mocks["report_results"].assert_called_once()


if __name__ == "__main__":
    unittest.main()
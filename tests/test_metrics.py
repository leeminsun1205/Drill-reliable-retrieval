import math
import unittest

from drill_ir.evaluation import (
    evaluate_fixed_cutoffs,
    evaluate_predictions,
    evaluate_rankings,
    evaluate_oracle_prefix,
    macro_recall_at_k,
    select_by_score_gap,
    tune_score_gap,
    tune_score_thresholds,
)


class DrillMetricsTest(unittest.TestCase):
    def test_ranking_diagnostics_with_duplicates_short_and_missing_rankings(self) -> None:
        macro, rows = evaluate_rankings({1: [10, 30], 2: [40]}, {1: [20, 20, 30]}, [1, 3])
        self.assertEqual(rows[1][1], {"precision": 0, "recall": 0, "hit_rate": 0, "mrr": 0, "ndcg": 0})
        self.assertAlmostEqual(rows[1][3]["ndcg"], 1 / (1 + math.log2(3)))
        self.assertEqual(rows[1][3]["precision"], 1 / 3)
        self.assertEqual(macro[3]["mrr"], 0.25)
        self.assertEqual(macro[3]["hit_rate"], 0.5)
        self.assertEqual(macro[3]["recall"], 0.25)
        self.assertEqual(rows[2][3]["ndcg"], 0.0)

    def test_fixed_cutoffs_reuse_one_ranking(self) -> None:
        results = evaluate_fixed_cutoffs(
            gold={1: [10, 30], 2: [40]},
            rankings={1: [10, 20, 30], 2: [50, 40, 60]},
            cutoffs=[3, 1, 2, 2],
        )

        self.assertEqual(list(results), [1, 2, 3])
        self.assertAlmostEqual(results[1].precision, 0.5)
        self.assertAlmostEqual(results[1].recall, 0.25)
        self.assertAlmostEqual(results[2].precision, 0.5)
        self.assertAlmostEqual(results[2].recall, 0.75)
        self.assertAlmostEqual(results[3].precision, 0.5)
        self.assertAlmostEqual(results[3].recall, 1.0)

    def test_fixed_cutoffs_reject_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_fixed_cutoffs({1: [10]}, {1: [10]}, [0])

    def test_threshold_tuning_finds_variable_size_policy(self) -> None:
        result = tune_score_thresholds(
            gold={1: [10, 20], 2: [40]},
            rankings={
                1: ([10, 20, 30], [4.0, 3.0, -1.0]),
                2: ([40, 50, 60], [2.0, 0.0, -2.0]),
            },
            fallback_cutoffs=[1, 2],
        )

        best = result["best_by_fallback_k"]["1"]
        self.assertEqual(best["threshold"], 3.0)
        self.assertEqual(best["precision"], 1.0)
        self.assertEqual(best["recall"], 1.0)
        self.assertEqual(best["output_size"]["mean"], 1.5)

    def test_score_gap_selects_query_specific_prefix_and_fallback(self) -> None:
        rankings = {
            1: ([10, 20, 30], [0.9, 0.8, 0.2]),
            2: ([40, 50, 60], [0.9, 0.85, 0.8]),
        }
        selected = select_by_score_gap(
            rankings, minimum_gap=0.2, fallback_k=1, maximum_k=3
        )
        self.assertEqual(selected, {1: [10, 20], 2: [40]})

        tuned = tune_score_gap(
            {1: [10, 20], 2: [40]}, rankings,
            fallback_cutoffs=[1], maximum_cutoffs=[3],
        )
        self.assertEqual(tuned["best"]["f2"], 1.0)

    def test_oracle_prefix_is_labeled_and_uses_best_per_query_cutoff(self) -> None:
        result = evaluate_oracle_prefix(
            {1: [10, 20], 2: [40]},
            {1: ([10, 20, 30], [3, 2, 1]), 2: ([40, 50], [2, 1])},
            maximum_k=3,
        )
        self.assertEqual(result["label"], "oracle_upper_bound_not_deployable")
        self.assertEqual(result["f2"], 1.0)

    def test_macro_precision_recall_then_f2(self) -> None:
        metrics = evaluate_predictions(
            gold={1: [2, 5], 2: [7]},
            predictions={1: [2, 3, 5], 2: []},
        )
        self.assertAlmostEqual(metrics.precision, 1 / 3)
        self.assertAlmostEqual(metrics.recall, 1 / 2)
        self.assertAlmostEqual(metrics.f2, 5 / 11)

    def test_duplicate_ids_do_not_change_set_metrics(self) -> None:
        metrics = evaluate_predictions(gold={1: [2, 2, 5]}, predictions={1: [2, 2, 5]})
        self.assertEqual(metrics.precision, 1.0)
        self.assertEqual(metrics.recall, 1.0)
        self.assertEqual(metrics.f2, 1.0)

    def test_unknown_prediction_qid_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_predictions(gold={1: [2]}, predictions={1: [2], 9: [3]})

    def test_macro_recall_at_k(self) -> None:
        recalls = macro_recall_at_k(
            gold={1: [2, 5], 2: [7]},
            rankings={1: [2, 3, 5], 2: [8, 7, 9]},
            cutoffs=[1, 2, 3],
        )
        self.assertAlmostEqual(recalls[1], 1 / 4)
        self.assertAlmostEqual(recalls[2], 3 / 4)
        self.assertEqual(recalls[3], 1.0)

    def test_macro_recall_at_k_missing_ranking_is_zero(self) -> None:
        recalls = macro_recall_at_k(
            gold={1: [2], 2: [7]}, rankings={1: [2]}, cutoffs=[1]
        )
        self.assertEqual(recalls[1], 0.5)

    def test_macro_recall_at_k_rejects_invalid_cutoff(self) -> None:
        with self.assertRaises(ValueError):
            macro_recall_at_k(gold={1: [2]}, rankings={1: [2]}, cutoffs=[0])
        with self.assertRaises(ValueError):
            macro_recall_at_k(gold={1: [2]}, rankings={1: [2]}, cutoffs=[1.5])


if __name__ == "__main__":
    unittest.main()

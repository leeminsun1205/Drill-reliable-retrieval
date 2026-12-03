"""Retrieval evaluation metrics and analysis."""

from .metrics import (
    DrillMetrics,
    RANKING_CONVENTION,
    evaluate_fixed_cutoffs,
    evaluate_predictions,
    evaluate_rankings,
    evaluate_oracle_prefix,
    select_by_score_gap,
    tune_score_gap,
    macro_recall_at_k,
    tune_score_thresholds,
)

__all__ = [
    "DrillMetrics",
    "RANKING_CONVENTION",
    "evaluate_fixed_cutoffs",
    "evaluate_predictions",
    "evaluate_rankings",
    "evaluate_oracle_prefix",
    "select_by_score_gap",
    "tune_score_gap",
    "macro_recall_at_k",
    "tune_score_thresholds",
]

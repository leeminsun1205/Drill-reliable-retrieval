"""Config-driven experiment orchestration."""

from datetime import datetime, timezone
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
from typing import Any

import yaml

from drill_ir.data import iter_articles, load_queries, validate_dataset
from drill_ir.evaluation import (
    RANKING_CONVENTION,
    evaluate_fixed_cutoffs,
    evaluate_predictions,
    evaluate_rankings,
    macro_recall_at_k,
    tune_score_thresholds,
)
from drill_ir.reranking import build_reranker
from drill_ir.retrieval import build_retriever, ChunkRetrievalResult
from drill_ir.data.models import RetrievalResult
from drill_ir.preprocessing import Chunk
from drill_ir.runtime_resources import cuda_snapshot
from drill_ir.text_features import chunk_pair_features


def _git_info() -> dict[str, Any]:
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return {"git_revision": revision, "git_dirty": dirty}


def deterministic_split(items: list[Any], *, dev_fraction: float, seed: int) -> tuple[list[Any], list[Any]]:
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be between 0 and 1")
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    dev_size = max(1, round(len(shuffled) * dev_fraction))
    dev_qids = {item.qid for item in shuffled[:dev_size]}
    train = [item for item in items if item.qid not in dev_qids]
    dev = [item for item in items if item.qid in dev_qids]
    return train, dev


def _retrieval_artifacts(retriever: Any) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    component_getter = getattr(retriever, "component_results", None)
    components = (
        {name: list(values) for name, values in component_getter().items()}
        if callable(component_getter)
        else {}
    )
    feedback_getter = getattr(retriever, "feedback_records", None)
    feedback = feedback_getter() if callable(feedback_getter) else {}
    return components, feedback


def _write_stage_handoff(
    path: Path,
    *,
    first_stage: list[RetrievalResult],
    chunks: list[ChunkRetrievalResult] | None,
    components: dict[str, list[RetrievalResult]],
    feedback: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    payload = {
        "schema_version": 1,
        "first_stage": [asdict(value) for value in first_stage],
        "chunks": (
            [
                {
                    "qid": value.qid,
                    "chunks": [asdict(chunk) for chunk in value.chunks],
                    "scores": list(value.scores),
                }
                for value in chunks
            ]
            if chunks is not None
            else None
        ),
        "components": {
            name: [asdict(value) for value in values]
            for name, values in components.items()
        },
        "feedback": feedback,
        "retriever_metadata": metadata,
    }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _read_stage_handoff(path: Path) -> tuple[
    list[RetrievalResult],
    list[ChunkRetrievalResult] | None,
    dict[str, list[RetrievalResult]],
    dict[str, Any],
    dict[str, Any],
]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(f"Unsupported retrieval handoff schema: {path}")
    first_stage = [
        RetrievalResult(row["qid"], tuple(row["aids"]), tuple(row["scores"]))
        for row in payload["first_stage"]
    ]
    chunks = None
    if payload["chunks"] is not None:
        chunks = [
            ChunkRetrievalResult(
                row["qid"],
                tuple(
                    Chunk(
                        **{
                            **chunk,
                            "structure_path": tuple(chunk.get("structure_path", ())),
                            "source_spans": tuple(
                                tuple(span) for span in chunk.get("source_spans", ())
                            ),
                        }
                    )
                    for chunk in row["chunks"]
                ),
                tuple(row["scores"]),
            )
            for row in payload["chunks"]
        ]
    components = {
        name: [
            RetrievalResult(row["qid"], tuple(row["aids"]), tuple(row["scores"]))
            for row in values
        ]
        for name, values in payload["components"].items()
    }
    qids = [value.qid for value in first_stage]
    if len(qids) != len(set(qids)):
        raise ValueError("Retrieval handoff contains duplicate query IDs")
    if any(len(value.aids) != len(value.scores) for value in first_stage):
        raise ValueError("Retrieval handoff has mismatched first-stage IDs and scores")
    if chunks is not None:
        if {value.qid for value in chunks} != set(qids):
            raise ValueError("Retrieval handoff chunk/query coverage is incomplete")
        if any(len(value.chunks) != len(value.scores) for value in chunks):
            raise ValueError("Retrieval handoff has mismatched chunks and scores")
    if any({value.qid for value in values} != set(qids) for values in components.values()):
        raise ValueError("Retrieval handoff component/query coverage is incomplete")
    return first_stage, chunks, components, payload["feedback"], payload["retriever_metadata"]


def _exec_reranking_stage(handoff_path: Path) -> None:
    environment = dict(os.environ)
    environment["DRILL_RETRIEVAL_HANDOFF"] = str(handoff_path)
    print(f"[experiment] Retrieval artifact valid; replacing process before reranking: {handoff_path}", flush=True)
    os.execvpe(sys.executable, [sys.executable, *sys.argv], environment)


def _finish_retrieval_only(
    handoff_path: Path,
    *,
    config: dict[str, Any],
    expected_qids: set[int],
) -> Path:
    """Validate and freeze a retrieval handoff without loading a reranker."""
    first_stage, chunks, components, _, retriever_metadata = _read_stage_handoff(
        handoff_path
    )
    actual_qids = {result.qid for result in first_stage}
    if actual_qids != expected_qids:
        raise ValueError("Retrieval-only handoff query coverage is incomplete")
    if chunks is None:
        raise ValueError("Retrieval-only handoff has no chunk candidates")
    run_dir = handoff_path.parent
    config_path = run_dir / "config.yaml"
    with config_path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, allow_unicode=True, sort_keys=False)
    digest = hashlib.sha256(handoff_path.read_bytes()).hexdigest()
    hybrid = config["retrieval"]["hybrid"]
    reference = hybrid["reference_expansion"]
    reranking = config["reranking"]
    retrieval_contract = {
        "rrf_k": int(hybrid["rrf_k"]),
        "weights": {
            "bm25": float(hybrid["sparse_weight"]),
            **{
                str(component["name"]): float(component["weight"])
                for component in hybrid["dense_components"]
            },
        },
        "candidate_budget": int(reranking["candidate_pool_size"]),
        "retrieved_chunk_depth": int(reranking["retrieved_chunk_depth"]),
        "reference_enabled": bool(reference["enabled"]),
        "reference_scopes": list(reference["scopes"]),
        "reference_seed_top_k": int(reference["seed_top_k"]),
        "reference_max_expansions": int(reference["max_expansions"]),
        "same_law_neighbor_expansion": bool(
            hybrid["same_law_neighbor_expansion"]["enabled"]
        ),
        "candidate_source": str(reranking["candidate_source"]),
        "chunk_candidate_selection": str(hybrid["chunk_candidate_selection"]),
    }
    manifest = {
        "schema_version": 2,
        "selection": "frozen_dev_retrieval_handoff",
        "handoff_file": handoff_path.name,
        "handoff_sha256": digest,
        "experiment_name": config["experiment_name"],
        "seed": int(config["seed"]),
        "dev_queries": len(actual_qids),
        "first_stage_rows": len(first_stage),
        "chunk_rows": len(chunks),
        "chunk_candidates": sum(len(result.chunks) for result in chunks),
        "component_names": sorted(components),
        "retrieval_contract": retrieval_contract,
        "retriever_metadata": retriever_metadata,
        "config_file": config_path.name,
    }
    (run_dir / "retrieval_handoff_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        "[experiment] Frozen retrieval-only handoff ready: "
        f"{handoff_path} sha256={digest} queries={len(actual_qids)}",
        flush=True,
    )
    return run_dir


def run_experiment(config: dict[str, Any]) -> Path:
    started = time.perf_counter()
    cuda_snapshot("experiment:process_start")
    seed = int(config["seed"])
    data = config["data"]
    report = validate_dataset(data["corpus_path"], data["train_path"])
    if not report.valid:
        raise ValueError(f"Fatal dataset validation failure: {report.to_dict()}")

    articles = list(iter_articles(data["corpus_path"], include_blank=False))
    queries = load_queries(data["train_path"])
    _, dev_queries = deterministic_split(
        queries, dev_fraction=float(data["dev_fraction"]), seed=seed
    )

    method = config["method"]
    if method == "organizer_two_stage":
        raise NotImplementedError(
            "The organizer papers identify final output_k=2 but not the cross-encoder, "
            "BM25 candidate depth, training hyperparameters, or any score threshold. "
            "Set these explicitly and implement the reranker before running this config."
        )
    retrieve_k = int(config["retrieval"]["top_k"])
    output_k = int(config["retrieval"]["output_k"])
    if output_k > retrieve_k:
        raise ValueError("retrieval.output_k cannot exceed retrieval.top_k")
    handoff_value = os.environ.get("DRILL_RETRIEVAL_HANDOFF")
    resumed = bool(handoff_value and Path(handoff_value).is_file())
    retriever = None
    retrieved_chunk_candidates = None
    retriever_metadata = None
    if resumed:
        (
            first_stage_ranked,
            retrieved_chunk_candidates,
            component_results_data,
            feedback_data,
            retriever_metadata,
        ) = _read_stage_handoff(Path(str(handoff_value)))
        reranking_config = config.get("reranking", {})
        smoke_limit = reranking_config.get("smoke_query_limit")
        if smoke_limit is not None:
            smoke_limit = int(smoke_limit)
            if smoke_limit <= 0:
                raise ValueError("reranking.smoke_query_limit must be positive")
            selected_qids = {query.qid for query in dev_queries[:smoke_limit]}
            dev_queries = [query for query in dev_queries if query.qid in selected_qids]
            first_stage_ranked = [
                value for value in first_stage_ranked if value.qid in selected_qids
            ]
            if retrieved_chunk_candidates is not None:
                retrieved_chunk_candidates = [
                    value
                    for value in retrieved_chunk_candidates
                    if value.qid in selected_qids
                ]
            component_results_data = {
                name: [value for value in values if value.qid in selected_qids]
                for name, values in component_results_data.items()
            }
            print(
                f"[experiment] Reranker smoke subset: {len(dev_queries)} queries",
                flush=True,
            )
        cuda_snapshot("experiment:reranking_process_start")
    else:
        retrieval_method = "hybrid" if method == "hybrid_reranker" else method
        retriever = build_retriever(
            retrieval_method,
            config["retrieval"],
            config.get("runtime", {}),
        )
        cuda_snapshot("experiment:after_build_retriever")
        cuda_snapshot("experiment:before_retriever_fit")
        retriever.fit(articles)
        cuda_snapshot("experiment:after_retriever_fit")
        first_stage_ranked = retriever.retrieve(dev_queries, top_k=retrieve_k)
        cuda_snapshot("experiment:after_first_stage_retrieve")
        component_results_data, feedback_data = _retrieval_artifacts(retriever)
    ranked = first_stage_ranked
    reranker = None
    if method == "hybrid_reranker":
        reranking_config = config.get("reranking")
        if not isinstance(reranking_config, dict):
            raise ValueError("hybrid_reranker requires a reranking mapping")
        candidate_pool_size = int(reranking_config.get("candidate_pool_size", 50))
        if not output_k <= candidate_pool_size <= retrieve_k:
            raise ValueError(
                "reranking.candidate_pool_size must be between output_k and retrieval.top_k"
            )
        candidate_source = str(reranking_config.get("candidate_source", "article_rechunk"))
        if resumed:
            cuda_snapshot("experiment:before_reranker_build")
            reranker = build_reranker(reranking_config, config.get("runtime", {}))
            if candidate_source == "article_rechunk":
                candidate_aids = {
                    aid
                    for result in first_stage_ranked
                    for aid in result.aids[:candidate_pool_size]
                }
                reranker.fit([article for article in articles if article.aid in candidate_aids])
                ranked = reranker.rerank(dev_queries, first_stage_ranked)
            elif candidate_source == "retrieved_chunks" and retrieved_chunk_candidates is not None:
                ranked = reranker.rerank_chunks(dev_queries, retrieved_chunk_candidates)
            else:
                raise ValueError("Retrieval handoff is missing required chunk candidates")
            cuda_snapshot("experiment:after_reranking")
        elif candidate_source == "article_rechunk":
            candidate_aids = {
                aid
                for result in first_stage_ranked
                for aid in result.aids[:candidate_pool_size]
            }
            candidate_articles = [article for article in articles if article.aid in candidate_aids]
            retriever_metadata = retriever.run_metadata()
            component_results_data, feedback_data = _retrieval_artifacts(retriever)
            run_dir = Path(config["output"]["root_dir"]) / str(config["experiment_name"])
            run_dir.mkdir(parents=True, exist_ok=True)
            handoff_path = run_dir / "retrieval_stage_handoff.json"
            _write_stage_handoff(handoff_path, first_stage=first_stage_ranked, chunks=None, components=component_results_data, feedback=feedback_data, metadata=retriever_metadata)
            if bool(config.get("runtime", {}).get("stop_after_retrieval_handoff", False)):
                return _finish_retrieval_only(
                    handoff_path,
                    config=config,
                    expected_qids={query.qid for query in dev_queries},
                )
            _exec_reranking_stage(handoff_path)
        elif candidate_source == "retrieved_chunks":
            dense_depth = int(reranking_config.get("retrieved_chunk_depth", candidate_pool_size))
            retrieve_chunks = getattr(retriever, "retrieve_chunks", None)
            if not callable(retrieve_chunks):
                raise TypeError("retrieved_chunks requires a retriever with chunk evidence")
            retrieved_chunk_candidates = retrieve_chunks(
                dev_queries,
                top_k=candidate_pool_size,
                dense_depth=dense_depth,
            )
            cuda_snapshot("experiment:after_chunk_candidate_retrieve")
            retriever_metadata = retriever.run_metadata()
            component_results_data, feedback_data = _retrieval_artifacts(retriever)
            run_dir = Path(config["output"]["root_dir"]) / str(config["experiment_name"])
            run_dir.mkdir(parents=True, exist_ok=True)
            handoff_path = run_dir / "retrieval_stage_handoff.json"
            _write_stage_handoff(handoff_path, first_stage=first_stage_ranked, chunks=retrieved_chunk_candidates, components=component_results_data, feedback=feedback_data, metadata=retriever_metadata)
            if bool(config.get("runtime", {}).get("stop_after_retrieval_handoff", False)):
                return _finish_retrieval_only(
                    handoff_path,
                    config=config,
                    expected_qids={query.qid for query in dev_queries},
                )
            _exec_reranking_stage(handoff_path)
        else:
            raise ValueError(
                "reranking.candidate_source must be 'article_rechunk' or 'retrieved_chunks'"
            )
    predictions = {result.qid: result.aids[:output_k] for result in ranked}
    final_rankings = {result.qid: result.aids for result in ranked}
    if retrieved_chunk_candidates is None:
        candidate_rankings = {result.qid: result.aids for result in first_stage_ranked}
    else:
        candidate_rankings = {
            result.qid: tuple(dict.fromkeys(chunk.aid for chunk in result.chunks))
            for result in retrieved_chunk_candidates
        }
    gold = {query.qid: query.relevant_aids for query in dev_queries}
    metrics = evaluate_predictions(gold, predictions)
    evaluation_config = config.get("evaluation", {})
    recall_cutoffs = list(evaluation_config.get("recall_at_k", []))
    if any(cutoff > retrieve_k for cutoff in recall_cutoffs):
        raise ValueError("evaluation.recall_at_k cutoffs cannot exceed retrieval.top_k")
    recall_at_k = (
        macro_recall_at_k(gold, candidate_rankings, recall_cutoffs)
        if recall_cutoffs
        else {}
    )
    output_cutoffs = list(evaluation_config.get("output_k_values", [output_k]))
    if output_k not in output_cutoffs:
        output_cutoffs.append(output_k)
    maximum_output_cutoff = (
        int(config.get("reranking", {}).get("candidate_pool_size", retrieve_k))
        if method == "hybrid_reranker"
        else retrieve_k
    )
    if any(cutoff > maximum_output_cutoff for cutoff in output_cutoffs):
        raise ValueError(
            "evaluation.output_k_values cannot exceed the available final ranking depth"
        )
    fixed_cutoff_metrics = evaluate_fixed_cutoffs(gold, final_rankings, output_cutoffs)
    ranking_macro, ranking_per_query = evaluate_rankings(gold, final_rankings, output_cutoffs)
    threshold_metrics = None
    threshold_config = evaluation_config.get("threshold_sweep", {})
    if reranker is not None and bool(threshold_config.get("enabled", False)):
        scored_rankings = {
            result.qid: (result.aids, result.scores)
            for result in ranked
        }
        threshold_metrics = tune_score_thresholds(
            gold,
            scored_rankings,
            threshold_config.get("fallback_k_values", [1, 2]),
        )

    run_dir = Path(config["output"]["root_dir"]) / str(config["experiment_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, allow_unicode=True, sort_keys=False)
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as stream:
        metrics_payload = {
            **metrics.to_dict(),
            "recall_at_k": {str(k): value for k, value in recall_at_k.items()},
        }
        json.dump(metrics_payload, stream, ensure_ascii=False, indent=2)
    with (run_dir / "metrics_by_output_k.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "selection": "fixed_top_k",
                "primary_output_k": output_k,
                "results": {
                    str(cutoff): cutoff_metrics.to_dict()
                    for cutoff, cutoff_metrics in fixed_cutoff_metrics.items()
                },
            },
            stream,
            ensure_ascii=False,
            indent=2,
        )
    with (run_dir / "ranking_metrics.json").open("w", encoding="utf-8") as stream:
        json.dump({
            "ranking_convention": RANKING_CONVENTION,
            "stage": "reranker" if reranker is not None else "first_stage",
            "queries": len(gold),
            "results": ranking_macro,
        }, stream, indent=2)
    with (run_dir / "ranking_metrics_per_query.jsonl").open("w", encoding="utf-8") as stream:
        for qid, metrics_at_k in ranking_per_query.items():
            stream.write(json.dumps({"qid": qid, "metrics_at_k": metrics_at_k}) + "\n")
    if threshold_metrics is not None:
        with (run_dir / "metrics_by_score_threshold.json").open(
            "w", encoding="utf-8"
        ) as stream:
            json.dump(threshold_metrics, stream, ensure_ascii=False, indent=2)
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for result in ranked:
            record = {
                "qid": result.qid,
                "retrieved_aids": list(result.aids),
                "scores": list(result.scores),
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    if reranker is not None:
        with (run_dir / "first_stage_predictions.jsonl").open(
            "w", encoding="utf-8"
        ) as stream:
            for result in first_stage_ranked:
                record = {
                    "qid": result.qid,
                    "retrieved_aids": list(result.aids),
                    "scores": list(result.scores),
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    if retrieved_chunk_candidates is not None:
        query_by_qid = {query.qid: query for query in dev_queries}
        score_getter = getattr(reranker, "chunk_scores_by_qid", None)
        reranker_chunk_scores = score_getter() if callable(score_getter) else {}
        with (run_dir / "reranker_chunk_candidates.jsonl").open(
            "w", encoding="utf-8"
        ) as stream:
            for result in retrieved_chunk_candidates:
                scores = reranker_chunk_scores.get(result.qid)
                if scores is None or not scores or len(scores) > len(result.chunks):
                    raise RuntimeError(
                        f"Missing aligned per-chunk reranker scores for qid={result.qid}"
                    )
                scored_chunks = result.chunks[: len(scores)]
                fusion_scores = result.scores[: len(scores)]
                query = query_by_qid[result.qid]
                record = {
                    "qid": result.qid,
                    "chunks": [
                        {
                            "chunk_id": chunk.chunk_id,
                            "aid": chunk.aid,
                            "chunk_index": chunk.chunk_index,
                            "chunk_type": chunk.chunk_type,
                            "char_start": chunk.char_start,
                            "char_end": chunk.char_end,
                            "token_count": chunk.token_count,
                            "fusion_score": score,
                            "reranker_score": reranker_score,
                            **chunk_pair_features(query.question, chunk.text),
                        }
                        for chunk, score, reranker_score in zip(
                            scored_chunks, fusion_scores, scores
                        )
                    ],
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    if component_results_data:
        components = component_results_data
        indexed_components = {
            name: {result.qid: result for result in results}
            for name, results in components.items()
        }
        with (run_dir / "component_rankings.jsonl").open("w", encoding="utf-8") as stream:
            for query in dev_queries:
                record: dict[str, Any] = {"qid": query.qid, "components": {}}
                for name, by_qid in indexed_components.items():
                    result = by_qid[query.qid]
                    record["components"][name] = {
                        "retrieved_aids": list(result.aids),
                        "scores": list(result.scores),
                    }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    if feedback_data:
        (run_dir / "retrieval_feedback.json").write_text(
            json.dumps(feedback_data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    (run_dir / "split_dev_qids.json").write_text(
        json.dumps([query.qid for query in dev_queries], indent=2), encoding="utf-8"
    )
    run_info = {
        "experiment_name": config["experiment_name"],
        "method": method,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "runtime_seconds": time.perf_counter() - started,
        "dataset_validation": report.to_dict(),
        "indexed_articles": len(articles),
        "dev_queries": len(dev_queries),
        "retriever": (
            retriever_metadata
            if retriever_metadata is not None
            else (retriever.run_metadata() if hasattr(retriever, "run_metadata") else {})
        ),
        "reranker": (
            reranker.run_metadata() if reranker is not None else None
        ),
        **_git_info(),
    }
    with (run_dir / "run_info.json").open("w", encoding="utf-8") as stream:
        json.dump(run_info, stream, ensure_ascii=False, indent=2)
    return run_dir

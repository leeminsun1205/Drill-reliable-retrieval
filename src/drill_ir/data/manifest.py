"""Validate a pinned DRiLL dataset snapshot and its historical split."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tarfile
import unicodedata

from .io import ordered_article_ids
from .validation import read_rows, validate_query_rows, validate_rows


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _split_report(train: list[dict], qids: list[int], dev_ids: object) -> dict:
    if not isinstance(dev_ids, list) or any(type(qid) is not int for qid in dev_ids):
        raise ValueError("The development split must be an array of integer qids.")
    dev = set(dev_ids)
    if len(dev) != len(dev_ids) or not dev < set(qids) or not dev:
        raise ValueError("Development qids must be unique and form a nonempty subset of train.parquet.")

    groups: dict[str, list[int]] = defaultdict(list)
    for qid, row in zip(qids, train, strict=True):
        key = " ".join(unicodedata.normalize("NFC", row["question"]).casefold().split())
        groups[key].append(qid)
    overlaps = []
    for group in groups.values():
        group_dev = dev.intersection(group)
        group_train = set(group) - dev
        if group_dev and group_train:
            overlaps.append({"train_qids": sorted(group_train), "dev_qids": sorted(group_dev)})

    return {
        "train_queries": len(qids) - len(dev),
        "dev_queries": len(dev),
        "duplicate_query_groups_across_split": overlaps,
        "sensitivity_excluded_dev_qids": sorted({qid for group in overlaps for qid in group["dev_qids"]}),
    }


def validate_manifest(path: Path, *, overrides: dict[str, Path] | None = None) -> dict:
    """Verify file hashes before checking schemas, IDs, labels and split membership."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("manifest_version") != 1:
        raise ValueError("Expected DRiLL manifest_version 1.")

    resolved: dict[str, Path] = {}
    files: dict[str, dict] = {}
    checks: dict[str, object] = {}
    errors: list[str] = []
    overrides = overrides or {}
    split_bytes = None
    for role, spec in manifest["files"].items():
        source = overrides.get(role, Path(spec["path"]))
        if role not in overrides and not source.exists() and "fallback_path" in spec:
            fallback = Path(spec["fallback_path"])
            if fallback.exists():
                source = fallback
        item = {"path": str(source), "expected_sha256": spec["sha256"]}
        files[role] = item
        if not source.is_file():
            item["status"] = "unavailable"
            if role in overrides or source.exists() or not spec.get("optional", False):
                errors.append(f"{role}: expected a file at {source}")
            continue

        if role == "dev_split":
            if "member" in spec and role not in overrides:
                try:
                    with tarfile.open(source) as archive:
                        member = archive.extractfile(spec["member"])
                        if member is None:
                            raise ValueError("Split archive member must be a file.")
                        with member:
                            split_bytes = member.read()
                except (tarfile.TarError, KeyError) as error:
                    raise ValueError(f"Cannot read split member {spec['member']} from {source}.") from error
                item["member"] = spec["member"]
            else:
                split_bytes = source.read_bytes()
            actual = hashlib.sha256(split_bytes).hexdigest()
        else:
            actual = _file_sha256(source)
        item["sha256"] = actual
        item["status"] = "verified" if actual == spec["sha256"] else "hash_mismatch"
        if actual == spec["sha256"]:
            resolved[role] = source
        else:
            errors.append(f"{role}: SHA-256 mismatch at {source}")

    if not errors:
        try:
            _validate_contents(manifest, resolved, split_bytes, checks, errors)
        except (OSError, ValueError) as error:
            errors.append(str(error))

    return {
        "dataset": manifest["dataset"],
        "manifest_version": manifest["manifest_version"],
        "status": "failed" if errors else "passed",
        "files": files,
        "checks": checks,
        "errors": errors,
    }


def _validate_contents(
    manifest: dict, paths: dict[str, Path], split_bytes: bytes | None,
    checks: dict[str, object], errors: list[str],
) -> None:
    corpus = read_rows(paths["enriched_parquet"])
    train = read_rows(paths["train_queries"])
    validation = validate_rows(corpus, train, require_metadata=True)
    checks["enriched_corpus_and_train"] = validation.to_dict()
    if not validation.valid:
        errors.append("Enriched corpus or labeled queries fail ID or relevance checks.")

    json_corpus = read_rows(paths["enriched_json"])
    validate_rows(json_corpus, train, require_metadata=True)
    checks["json_parquet_equal"] = json_corpus == corpus
    del json_corpus
    if not checks["json_parquet_equal"]:
        errors.append("Enriched JSON and Parquet have different decoded rows.")

    corpus_ids = ordered_article_ids(corpus)
    id_bytes = json.dumps(corpus_ids, separators=(",", ":")).encode("ascii")
    checks["ordered_id_sha256"] = hashlib.sha256(id_bytes).hexdigest()
    if checks["ordered_id_sha256"] != manifest["ordered_id_sha256"]:
        errors.append("Enriched corpus document or article ID order differs from the pinned mapping.")

    checks["raw_ordered_id_match"] = None
    if "raw_corpus" in paths:
        raw = read_rows(paths["raw_corpus"])
        raw_validation = validate_rows(raw, train)
        checks["raw_corpus_and_train"] = raw_validation.to_dict()
        checks["raw_ordered_id_match"] = ordered_article_ids(raw) == corpus_ids
        if not raw_validation.valid or not checks["raw_ordered_id_match"]:
            errors.append("Raw corpus failed validation or its ID order differs from the enriched corpus.")

    train_qids = validate_query_rows(train, labeled=True)
    seen_qids = set(train_qids)
    for role in ("public_queries", "private_queries"):
        qids = validate_query_rows(read_rows(paths[role]), labeled=False)
        if len(set(qids)) != len(qids) or seen_qids.intersection(qids):
            errors.append(f"{role} contains duplicate IDs within or across query files.")
        seen_qids.update(qids)
        checks[role] = len(qids)

    checks["dev_split"] = (
        _split_report(train, train_qids, json.loads(split_bytes)) if split_bytes is not None else None
    )

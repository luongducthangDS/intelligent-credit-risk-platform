"""Verify source provenance and describe out-of-fold performance by input availability."""

from hashlib import file_digest, sha256
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


MANIFEST = Path(__file__).resolve().parents[1] / "docs/home-credit-hf-source.json"


def verify_manifest(source: Path, manifest: Path = MANIFEST) -> dict:
    document = json.loads(manifest.read_text(encoding="utf-8"))
    root = source.resolve()
    observed = {p.relative_to(root).as_posix() for p in root.glob("*/*.parquet") if p.is_file()}
    expected = {entry["file"] for entry in document["files"]}
    if observed != expected:
        raise ValueError("Parquet shard names differ from the published manifest")
    for entry in document["files"]:
        path = (root / entry["file"]).resolve()
        if not path.is_relative_to(root) or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Invalid source size or path: {entry['file']}")
        with path.open("rb") as contents:
            if file_digest(contents, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"Source hash mismatch: {entry['file']}")
    digest = sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"dataset": document["dataset"], "revision": document["main_revision"],
            "manifest_sha256_canonical": digest, "verified_shards": len(expected)}


def slice_scores(oof: pd.DataFrame, snapshot: pd.DataFrame) -> list[dict]:
    frame = oof.merge(snapshot, on="application_id", how="inner", validate="one_to_one")
    if len(frame) != len(oof):
        raise ValueError("Missing applicant snapshot in slice analysis")
    frame["loan_type"] = frame.is_revolving.map({0: "Khoản vay tiền mặt", 1: "Khoản vay quay vòng"}).fillna("Thiếu")
    frame["external_score_count"] = frame.observed_external_scores.astype(int)
    rows = []
    for field in ("loan_type", "external_score_count"):
        for group, part in frame.groupby(field):
            y = part.target
            metrics = {}
            for name in ("application", "relational"):
                scores = part[f"{name}_score"]
                metrics[name] = {
                    "ap": float(average_precision_score(y, scores)) if y.nunique() == 2 else None,
                    "roc_auc": float(roc_auc_score(y, scores)) if y.nunique() == 2 else None,
                    "brier": float(brier_score_loss(y, scores)),
                }
            rows.append({"field": field, "group": str(group), "rows": len(part),
                         "positives": int(y.sum()), "models": metrics})
    return rows

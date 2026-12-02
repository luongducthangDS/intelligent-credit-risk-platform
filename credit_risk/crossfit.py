"""Cross-fitted Home Credit evaluation and same-capacity review comparisons."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from .data import load_mart
from .model import log_odds
from .research_features import APPLICATION_FEATURES, FULL_FEATURES
from .research_evidence import slice_scores, verify_manifest


CAPACITIES = (0.01, 0.05, 0.10, 0.20, 0.30)
MODELS = {"application": APPLICATION_FEATURES, "relational": FULL_FEATURES}
PARAMETERS = {
    "n_estimators": 850, "learning_rate": 0.045, "num_leaves": 31, "max_depth": 7,
    "min_child_samples": 110, "reg_alpha": 0.2, "reg_lambda": 8,
    "subsample": 0.90, "subsample_freq": 1, "colsample_bytree": 0.90,
    "n_jobs": 4, "deterministic": True, "force_col_wise": True,
    "verbosity": -1, "metric": "average_precision",
}


def rank_for_review(scores: np.ndarray, ids: np.ndarray) -> np.ndarray:
    values = np.where(np.isfinite(scores), scores, np.inf)
    order = np.lexsort((ids, -values))
    ranks = np.empty(len(scores), dtype=np.int64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def review_metrics(y, ranks, fraction: float) -> dict:
    k = max(1, int(round(fraction * len(y))))
    chosen = ranks <= k
    hits = int(y[chosen].sum())
    return {"reviewed": k, "captured": hits}


def scores(y, risk) -> dict:
    return {"ap": float(average_precision_score(y, risk)), "roc_auc": float(roc_auc_score(y, risk))}


def split_development(y, outer_train, seed: int):
    fit, reserved = train_test_split(
        outer_train, test_size=0.25, random_state=seed, stratify=y[outer_train]
    )
    stop, calibration = train_test_split(
        reserved, test_size=0.50, random_state=seed + 1, stratify=y[reserved]
    )
    return fit, stop, calibration


def crossfit(mart: pd.DataFrame, seed: int, folds: int = 5) -> tuple[pd.DataFrame, dict]:
    y = mart.target.to_numpy()
    ids = mart.application_id.to_numpy()
    if not mart.application_id.is_unique or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected unique labelled applications")
    oof = pd.DataFrame({"application_id": ids, "target": y})
    oof["fold"] = -1
    rules = mart.annuity_to_income.to_numpy()
    valid_rules = rules[np.isfinite(rules)]
    if not len(valid_rules):
        raise ValueError("No finite values in the review rule")
    oof["rule_score"] = np.where(np.isfinite(rules), rules, np.nextafter(valid_rules.max(), np.inf))
    fold_results = []
    importance = np.zeros(len(FULL_FEATURES))
    explanation_rows = 0
    max_additivity_error = 0.0
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (outer_train, outer_test) in enumerate(splitter.split(ids, y), start=1):
        fit, stop, cal = split_development(y, outer_train, seed + fold * 10)
        test_y = y[outer_test]
        oof.loc[outer_test, "fold"] = fold
        oof.loc[outer_test, "prevalence"] = y[fit].mean()
        fold_rule = rules[outer_test]
        fold_data = {
            "fold": fold, "fit": len(fit), "early_stop": len(stop), "calibration": len(cal),
            "test": len(outer_test), "positives": int(test_y.sum()), "models": {},
        }
        rule_ranks = rank_for_review(fold_rule, ids[outer_test])
        oof.loc[outer_test, "rule_rank"] = rule_ranks
        fold_data["models"]["rule"] = scores(test_y, oof.loc[outer_test, "rule_score"])
        for name, features in MODELS.items():
            data = mart[features]
            estimator = LGBMClassifier(random_state=seed + fold, **PARAMETERS)
            estimator.fit(
                data.iloc[fit], y[fit], eval_X=data.iloc[stop], eval_y=y[stop],
                callbacks=[early_stopping(60, first_metric_only=True, verbose=False)],
            )
            p_cal = estimator.predict_proba(data.iloc[cal])[:, 1]
            calibrator = LogisticRegression(max_iter=1000, C=1e6).fit(log_odds(p_cal), y[cal])
            if calibrator.coef_[0, 0] <= 0:
                raise ValueError(f"Nonpositive calibration slope for {name}, fold {fold}")
            raw_prob = estimator.predict_proba(data.iloc[outer_test])[:, 1]
            probability = calibrator.predict_proba(log_odds(raw_prob))[:, 1]
            ranks = rank_for_review(probability, ids[outer_test])
            oof.loc[outer_test, f"{name}_raw"] = raw_prob
            oof.loc[outer_test, f"{name}_score"] = probability
            oof.loc[outer_test, f"{name}_rank"] = ranks
            fold_data["models"][name] = {
                **scores(test_y, probability), "brier_raw": float(brier_score_loss(test_y, raw_prob)),
                "brier": float(brier_score_loss(test_y, probability)),
                "best_iteration": int(estimator.best_iteration_),
                "calibration_slope": float(calibrator.coef_[0, 0]),
            }
            if name == "relational":
                rng = np.random.default_rng(seed + fold)
                sample = data.iloc[rng.choice(outer_test, min(1024, len(outer_test)), replace=False)]
                contributions = estimator.booster_.predict(sample, pred_contrib=True)
                raw_margin = estimator.booster_.predict(sample, raw_score=True)
                error = float(np.max(np.abs(contributions.sum(axis=1) - raw_margin)))
                max_additivity_error = max(max_additivity_error, error)
                importance += np.abs(contributions[:, :-1]).sum(axis=0)
                explanation_rows += len(sample)
        fold_results.append(fold_data)
        print(f"Fold {fold}/{folds}: app AP={fold_data['models']['application']['ap']:.4f}, "
              f"relational AP={fold_data['models']['relational']['ap']:.4f}", flush=True)
    if oof.isna().any().any() or (oof.fold < 1).any() or max_additivity_error > 1e-7:
        raise ValueError("Incomplete OOF, or TreeSHAP additivity check failed")
    oof = oof.astype({f"{model}_rank": "int64" for model in ("rule", *MODELS)})
    return oof, {
        "folds": fold_results,
        "explainability": {
            "sample_size": explanation_rows, "max_additivity_error": max_additivity_error,
            "importance": sorted(
                [{"feature": f, "mean_abs_shap": float(a / explanation_rows)}
                 for f, a in zip(FULL_FEATURES, importance, strict=True)],
                key=lambda item: -item["mean_abs_shap"],
            ),
        },
    }


def aggregate_predictions(oof: pd.DataFrame, seed: int) -> dict:
    oof = oof.reset_index(drop=True)
    y = oof.target.to_numpy()
    n, positives = len(y), int(y.sum())
    model_names = ("rule", *MODELS)
    overall = {}
    decisions = {}
    budgets = []
    for model in model_names:
        value = oof[f"{model}_score"]
        overall[model] = scores(y, value)
        if model != "rule":
            overall[model]["brier"] = float(brier_score_loss(y, value))
            overall[model]["brier_raw"] = float(brier_score_loss(y, oof[f"{model}_raw"]))
    overall["prevalence_brier"] = float(brier_score_loss(y, oof.prevalence))

    for capacity in CAPACITIES:
        row = {"capacity": capacity, "models": {}}
        mask_by_model = {}
        for model in model_names:
            total_k = total_hits = 0
            mask = np.zeros(n, dtype=bool)
            for _, fold in oof.groupby("fold"):
                count = review_metrics(fold.target.to_numpy(), fold[f"{model}_rank"].to_numpy(), capacity)
                total_k += count["reviewed"]
                total_hits += count["captured"]
                mask[fold.index] = fold[f"{model}_rank"] <= count["reviewed"]
            row["models"][model] = {
                "reviewed": total_k, "captured": total_hits, "recall": total_hits / positives,
                "precision": total_hits / total_k, "lift": total_hits / total_k / (positives / n),
            }
            mask_by_model[model] = mask
        assert len({p["reviewed"] for p in row["models"].values()}) == 1
        if capacity == 0.10:
            decisions = mask_by_model
        budgets.append(row)

    effect = decisions["relational"][y == 1].astype(int) - decisions["application"][y == 1].astype(int)
    frequencies = np.bincount(effect + 1, minlength=3)
    draws = np.random.default_rng(seed).multinomial(positives, frequencies / positives, size=2000)
    delta = (draws[:, 2] - draws[:, 0]) / positives
    paired = {
        "capacity": 0.10, "recall_delta": float(effect.mean()),
        "conditional_ci95": np.quantile(delta, [0.025, 0.975]).tolist(), "replicates": 2000,
    }

    calibration = []
    for model in MODELS:
        for kind in ("raw", "score"):
            values = oof[f"{model}_{kind}"]
            frame = pd.DataFrame({"risk": values, "target": y, "bin": pd.qcut(values, 10, duplicates="drop")})
            table = frame.groupby("bin", observed=True).agg(
                mean_risk=("risk", "mean"), observed=("target", "mean"), rows=("target", "size")
            ).reset_index(drop=True)
            calibration += [{"model": model, "kind": kind, **r} for r in table.to_dict("records")]
    return {"rows": n, "positives": positives, "overall": overall, "capacity": budgets,
            "paired_at_10": paired, "calibration": calibration}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=20261202, type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    provenance = verify_manifest(args.source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".crossfit-", dir=output.parent) as tmp:
        staged = Path(tmp)
        mart, quality = load_mart(args.source.resolve(), staged, parquet=True, enriched=True, research=True)
        print(f"Verified mart: {len(mart):,} applications, {len(FULL_FEATURES)} model features", flush=True)
        oof, diagnostic = crossfit(mart, args.seed)
        evidence = {
            "seed": args.seed, "feature_counts": {model: len(cols) for model, cols in MODELS.items()},
            "features": MODELS, "parameters": PARAMETERS, "quality": quality,
            "versions": {pkg: version(pkg) for pkg in ("duckdb", "numpy", "pandas", "scikit-learn", "lightgbm")},
            **aggregate_predictions(oof, args.seed), **diagnostic,
        }
        evidence["provenance"] = provenance
        evidence["slices"] = slice_scores(oof, mart[["application_id", "is_revolving", "observed_external_scores"]])
        complete = staged / "complete"
        complete.mkdir()
        (complete / "evaluation.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with duckdb.connect() as con:
            con.register("predictions", oof)
            con.execute("COPY predictions TO ? (FORMAT PARQUET)", [str(complete / "oof.parquet")])
        complete.rename(output)
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()

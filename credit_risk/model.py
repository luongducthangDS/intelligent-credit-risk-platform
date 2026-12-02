"""Train, calibrate and evaluate on independent partitions."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import APPLICATION_FEATURES, FEATURES
from .policy import policy_curve, policy_summary, threshold_for_coverage


@dataclass
class Evaluation:
    metrics: dict
    holdout: pd.DataFrame
    calibration: pd.DataFrame
    policy: pd.DataFrame
    contributions: pd.DataFrame
    importance: pd.DataFrame


def split_applications(mart: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    if mart.target.value_counts().reindex([0, 1], fill_value=0).min() < 20:
        raise ValueError("Need at least 20 observations of each class for stratified evaluation")
    fit, remainder = train_test_split(mart, test_size=0.40, stratify=mart.target, random_state=seed)
    calibration, remainder = train_test_split(
        remainder, train_size=0.375, stratify=remainder.target, random_state=seed + 1
    )
    policy, holdout = train_test_split(
        remainder, train_size=0.40, stratify=remainder.target, random_state=seed + 2
    )
    parts = {"fit": fit, "calibration": calibration, "policy": policy, "holdout": holdout}
    if any(part.target.nunique() != 2 for part in parts.values()):
        raise ValueError("Each split must contain both labels")
    return parts


def log_odds(probability: np.ndarray) -> np.ndarray:
    p = np.clip(probability, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


def score_metrics(y: pd.Series, prob: np.ndarray) -> dict:
    fpr, tpr, _ = roc_curve(y, prob)
    return {
        "average_precision": float(average_precision_score(y, prob)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "ks": float(np.max(tpr - fpr)),
        "brier": float(brier_score_loss(y, prob)),
    }


def reliability(y: pd.Series, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    bins = np.linspace(0, 1, 11)
    frames = []
    for name, prob in predictions.items():
        frame = pd.DataFrame({"probability": prob, "target": y.to_numpy()})
        frame["band"] = pd.cut(prob, bins=bins, include_lowest=True)
        result = frame.groupby("band", observed=True).agg(
            observations=("target", "size"),
            mean_probability=("probability", "mean"),
            event_rate=("target", "mean"),
        ).reset_index()
        result["band"] = result.band.astype(str)
        result["model"] = name
        frames.append(result)
    return pd.concat(frames, ignore_index=True)


def tune_lightgbm(fit: pd.DataFrame, features: list[str], seed: int) -> tuple[LGBMClassifier, dict]:
    """Select tree complexity and stopping round within the fit partition."""
    subfit, validation = train_test_split(fit, test_size=0.20, stratify=fit.target, random_state=seed + 3)
    settings = {
        "shallow": dict(num_leaves=24, max_depth=6, min_child_samples=100, reg_alpha=0.2, reg_lambda=8),
        "balanced": dict(num_leaves=40, max_depth=7, min_child_samples=80, reg_alpha=0.2, reg_lambda=6),
        "deeper": dict(num_leaves=64, max_depth=8, min_child_samples=60, reg_alpha=0.3, reg_lambda=8),
    }
    common = dict(
        learning_rate=0.035, subsample=0.90, subsample_freq=1, colsample_bytree=0.90,
        random_state=seed, n_jobs=4, deterministic=True, force_col_wise=True, verbosity=-1,
        metric="average_precision",
    )
    results = {}
    for name, params in settings.items():
        candidate = LGBMClassifier(n_estimators=900, **common, **params)
        candidate.fit(
            subfit[features], subfit.target,
            eval_X=validation[features], eval_y=validation.target,
            callbacks=[early_stopping(60, first_metric_only=True, verbose=False)],
        )
        best_iteration = candidate.best_iteration_
        probability = candidate.predict_proba(validation[features], num_iteration=best_iteration)[:, 1]
        results[name] = {
            "params": params,
            "best_iteration": best_iteration,
            "validation_ap": float(average_precision_score(validation.target, probability)),
        }
    winner = max(results, key=lambda name: results[name]["validation_ap"])
    estimator = LGBMClassifier(n_estimators=results[winner]["best_iteration"], **common, **settings[winner])
    return estimator, {
        "selection_partition": "inner_validation_within_fit",
        "inner_fit_rows": len(subfit),
        "inner_validation_rows": len(validation),
        "chosen": winner,
        "common_params": common,
        "candidates": results,
    }


def run_evaluation(
    mart: pd.DataFrame,
    seed: int,
    coverage: float,
    *,
    base_features: list[str] | None = None,
    full_features: list[str] | None = None,
    reference_score: str = "annuity_to_income",
    baseline_name: str = "logistic_application",
    tune_boosting: bool = False,
) -> Evaluation:
    base_features = APPLICATION_FEATURES if base_features is None else base_features
    full_features = FEATURES if full_features is None else full_features
    parts = split_applications(mart, seed)
    fit, calibration, policy, test = (parts[key] for key in ("fit", "calibration", "policy", "holdout"))
    def logistic_baseline():
        return make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=seed),
        )

    fixed_lightgbm = LGBMClassifier(
        n_estimators=350, learning_rate=0.045, num_leaves=24,
        min_child_samples=35, reg_lambda=2, n_jobs=4,
        random_state=seed, deterministic=True, force_col_wise=True, verbosity=-1,
    )
    models = {
        baseline_name: (logistic_baseline(), base_features),
        "logistic_full": (logistic_baseline(), full_features),
        "random_forest": (
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                RandomForestClassifier(
                    n_estimators=160, max_depth=13, min_samples_leaf=35, n_jobs=4, random_state=seed
                ),
            ),
            full_features,
        ),
        "lightgbm": (fixed_lightgbm, full_features),
    }
    tuning = None
    if tune_boosting:
        tuned_lightgbm, tuning = tune_lightgbm(fit, full_features, seed)
        models["lightgbm_fixed"] = models["lightgbm"]
        models["lightgbm"] = (tuned_lightgbm, full_features)

    results, calibrated_test, raw_test, calibrated_policy = {}, {}, {}, {}
    for name, (estimator, cols) in models.items():
        estimator.fit(fit[cols], fit.target)
        calibrator = LogisticRegression(max_iter=1000, random_state=seed).fit(
            log_odds(estimator.predict_proba(calibration[cols])[:, 1]), calibration.target
        )
        policy_prob = estimator.predict_proba(policy[cols])[:, 1]
        calibrated_policy[name] = calibrator.predict_proba(log_odds(policy_prob))[:, 1]
        raw_test[name] = estimator.predict_proba(test[cols])[:, 1]
        calibrated_test[name] = calibrator.predict_proba(log_odds(raw_test[name]))[:, 1]
        results[name] = {
            "policy_selection": score_metrics(policy.target, calibrated_policy[name]),
            "holdout_uncalibrated": score_metrics(test.target, raw_test[name]),
            "holdout_calibrated": score_metrics(test.target, calibrated_test[name]),
        }
    selected = max(results, key=lambda name: results[name]["policy_selection"]["average_precision"])
    chosen_threshold = threshold_for_coverage(calibrated_policy[selected], coverage)
    rule_threshold = threshold_for_coverage(policy[reference_score].to_numpy(), coverage)
    holdout = test[["application_id", "target", "exposure_proxy", reference_score]].reset_index(drop=True)
    holdout["probability"] = calibrated_test[selected]
    for name, probability in calibrated_test.items():
        frozen_threshold = threshold_for_coverage(calibrated_policy[name], coverage)
        benchmark_holdout = holdout.assign(probability=probability)
        results[name]["holdout_policy"] = policy_summary(benchmark_holdout, frozen_threshold, 0.45)

    shap_model = selected if selected.startswith("lightgbm") else "lightgbm"
    shap_estimator = models[shap_model][0]
    raw = shap_estimator.booster_.predict(test[full_features], raw_score=True)
    contribution = shap_estimator.booster_.predict(test[full_features], pred_contrib=True)
    error = float(np.max(np.abs(contribution.sum(axis=1) - raw)))
    if error > 1e-7:
        raise ValueError(f"LightGBM SHAP sums do not match raw margins. Max error {error:.3g}")
    explanations = pd.DataFrame(contribution, columns=full_features + ["base_value"])
    explanations.insert(0, "application_id", holdout.application_id)
    explanations["raw_margin"] = raw
    importance = pd.DataFrame(
        {"feature": full_features, "mean_absolute_shap": np.abs(contribution[:, :-1]).mean(axis=0)}
    ).sort_values("mean_absolute_shap", ascending=False)

    metrics = {
        "seed": seed,
        "application_splits": {
            name: {"rows": len(part), "events": int(part.target.sum())} for name, part in parts.items()
        },
        "approval_target_on_policy_partition": coverage,
        "selected_model": selected,
        "models": results,
        "reference_score": reference_score,
        "reference_policy": policy_summary(holdout, rule_threshold, 0.45, score=reference_score),
        "selected_policy": policy_summary(holdout, chosen_threshold, 0.45),
        "all_approve": policy_summary(holdout, 1.0, 0.45),
        "shap": {"model": shap_model, "max_additivity_error": error},
    }
    if tuning is not None:
        metrics["lightgbm_tuning"] = tuning
        metrics["feature_count"] = len(full_features)
    return Evaluation(
        metrics,
        holdout,
        reliability(test.target, {f"{selected} raw": raw_test[selected], f"{selected} calibrated": calibrated_test[selected]}),
        policy_curve(holdout, calibrated_policy[selected]),
        explanations,
        importance,
    )

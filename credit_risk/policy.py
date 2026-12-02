"""Evaluate fixed credit-screening policies on a labelled offline holdout."""

import numpy as np
import pandas as pd


def threshold_for_coverage(scores: np.ndarray, coverage: float) -> float:
    """Return the inclusive threshold with the closest attainable approval count."""
    if not np.isfinite(coverage) or not 0 < coverage < 1:
        raise ValueError("Coverage must be between 0 and 1")
    scores = np.asarray(scores, dtype=float)
    eligible = scores[np.isfinite(scores)]
    if not len(eligible):
        raise ValueError("No finite scores available to freeze a policy threshold")
    unique, counts = np.unique(eligible, return_counts=True)
    thresholds = np.r_[np.nextafter(unique[0], -np.inf), unique]
    cumulative = np.r_[0, counts.cumsum()]
    return float(thresholds[np.argmin(np.abs(cumulative - coverage * len(scores)))])


def policy_summary(
    holdout: pd.DataFrame, threshold: float, lgd: float, score: str = "probability"
) -> dict:
    if not np.isfinite(lgd) or not 0 <= lgd <= 1:
        raise ValueError("LGD must be between 0 and 1")
    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    flags = holdout[score].notna() & (holdout[score] <= threshold)
    observed = holdout.target.to_numpy() == 1
    approved = flags.to_numpy()
    model_risk = holdout.loc[flags, "probability"]
    count = int(approved.sum())
    return {
        "threshold": float(threshold),
        "lgd": float(lgd),
        "applications": len(holdout),
        "approved": count,
        "approval_rate": count / len(holdout),
        "approved_events": int(np.sum(approved & observed)),
        "approved_event_rate": float(np.mean(observed[approved])) if count else None,
        "mean_approved_probability": float(model_risk.mean()) if count else None,
        "review_recall": float(np.mean(~approved[observed])) if observed.any() else None,
        "good_review_rate": float(np.mean(~approved[~observed])) if (~observed).any() else None,
        "exposure_proxy": float(holdout.loc[flags, "exposure_proxy"].sum()),
        "simulated_loss": float((model_risk * holdout.loc[flags, "exposure_proxy"]).sum() * lgd),
    }


def policy_curve(holdout: pd.DataFrame, policy_probabilities: np.ndarray) -> pd.DataFrame:
    grid = np.unique(np.r_[np.linspace(0.0, 1.0, 101), np.quantile(policy_probabilities, np.linspace(0, 1, 101))])
    return pd.DataFrame([policy_summary(holdout, float(threshold), 0.45) for threshold in grid])

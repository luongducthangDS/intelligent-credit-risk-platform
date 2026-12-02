"""Build an offline portfolio report from Kaggle CSVs or a labelled fictional fixture."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .data import ENRICHED_APPLICATION_FEATURES, ENRICHED_FEATURES, load_mart, segment_summary
from .demo import create_demo
from .model import run_evaluation
from .uci import UCI_BASE_FEATURES, UCI_FEATURES, load_uci_mart, uci_segment_summary


def run(
    source: Path | None,
    output: Path,
    seed: int,
    coverage: float,
    demo_size: int,
    *,
    uci: Path | None = None,
    home_credit_hf: Path | None = None,
    hf_profile: str = "core",
) -> dict:
    output = output.resolve()
    if output.exists():
        raise ValueError(f"Output already exists: {output}. Choose a new run directory.")
    if not 0 < coverage < 1:
        raise ValueError("Approval target must be between zero and one")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".credit-risk-", dir=output.parent) as tmp:
        work = Path(tmp)
        if uci is not None:
            data_source = "uci_card_clients"
            mart, quality = load_uci_mart(uci.resolve())
            evaluation = run_evaluation(
                mart, seed, coverage, base_features=UCI_BASE_FEATURES, full_features=UCI_FEATURES,
                reference_score="latest_utilization", baseline_name="logistic_snapshot",
            )
            segments = uci_segment_summary(mart)
        else:
            if home_credit_hf is not None:
                data_source = "home_credit_hf"
                source = home_credit_hf
            elif source is None:
                data_source = "synthetic_demo"
                source = work / "demo_data"
                create_demo(source, demo_size, seed)
            else:
                data_source = "home_credit"
            enriched = home_credit_hf is not None and hf_profile == "enriched"
            mart, quality = load_mart(source.resolve(), work, parquet=home_credit_hf is not None, enriched=enriched)
            if enriched:
                evaluation = run_evaluation(
                    mart, seed, coverage, base_features=ENRICHED_APPLICATION_FEATURES,
                    full_features=ENRICHED_FEATURES, tune_boosting=True,
                )
            else:
                evaluation = run_evaluation(mart, seed, coverage)
            segments = segment_summary(mart)
        summary = {
            "data_source": data_source,
            "versions": {
                package: version(package)
                for package in ("duckdb", "numpy", "pandas", "scikit-learn", "lightgbm")
            },
            **evaluation.metrics,
        }
        results = work / "results"
        results.mkdir()
        for name, document in (("metrics", summary), ("quality", quality)):
            (results / f"{name}.json").write_text(
                json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        for name, table in (
            ("segments", segments), ("calibration", evaluation.calibration),
            ("policy", evaluation.policy), ("feature_importance", evaluation.importance),
        ):
            table.to_csv(results / f"{name}.csv", index=False)
        with duckdb.connect() as con:
            con.register("holdout", evaluation.holdout)
            con.register("explanations", evaluation.contributions)
            for name in ("holdout", "explanations"):
                con.execute(f"COPY {name} TO ? (FORMAT PARQUET)", [str(results / f"{name}.parquet")])
        results.rename(output)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--data", type=Path, help="Directory with the four extracted Home Credit CSVs")
    inputs.add_argument("--home-credit-hf", type=Path, help="Directory containing four Home Credit Parquet inputs")
    inputs.add_argument("--uci", type=Path, help="Official UCI Default of Credit Card Clients CSV")
    inputs.add_argument("--demo", action="store_true", help="Generate deterministic fictional data")
    parser.add_argument("--hf-profile", choices=("core", "enriched"), default="core")
    parser.add_argument("--output", required=True, type=Path, help="New directory for this run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--approval-target", type=float, help="Target share outside priority review")
    parser.add_argument("--demo-size", type=int, default=12000)
    options = parser.parse_args()
    if options.hf_profile == "enriched" and options.home_credit_hf is None:
        parser.error("--hf-profile enriched requires --home-credit-hf")
    try:
        coverage = options.approval_target
        if coverage is None:
            coverage = 0.80 if options.uci else 0.70
        result = run(
            options.data, options.output, options.seed, coverage, options.demo_size,
            uci=options.uci, home_credit_hf=options.home_credit_hf, hf_profile=options.hf_profile,
        )
    except (ValueError, duckdb.Error) as error:
        parser.exit(2, f"Credit Risk: {error}\n")
    selected = result["selected_model"]
    ap = result["models"][selected]["holdout_calibrated"]["average_precision"]
    print(f"{result['data_source']}: wrote {options.output}; selected {selected}; holdout AP {ap:.4f}")


if __name__ == "__main__":
    main()

"""Validate and aggregate complete five-fold results from independent seeds.

No model, training entry point, plotting package or project helper is imported.
All requested dataset/seed inputs are checked before any summary is written.
Within-seed SD describes five folds (ddof=0). Across-seed SD describes the
seed-level five-fold means (ddof=1), never a pooled set of fifteen folds.

The curve interpolation and endpoint conventions reproduce the original
GTCC-MDA utils.py. A mean curve's numerical area is reported separately and
must not replace the mean of the recorded fold-level AUC/AUPR scores.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics
from typing import Any, Iterable

import numpy as np


METRICS = ("Accuracy", "Precision", "Recall", "F1", "AUC", "AUPR")
METRIC_LABELS = {"Accuracy": "Acc", "Precision": "Pre", "Recall": "Recall",
                 "F1": "F1", "AUC": "Auc", "AUPR": "Prc"}
SUMMARY_LABELS = {"Accuracy": "Accuracy", "Precision": "Precision", "Recall": "Recall",
                  "F1": "F1-score", "AUC": "AUC", "AUPR": "PRC"}
REQUIRED_CURVES = ("fprs_1.csv", "tprs_1.csv", "recalls_1.csv", "precisions_1.csv")
SD_FOLDS_DDOF = 0
SD_SEEDS_DDOF = 1
NON_COMPARABLE_PARAMETER_FIELDS = frozenset({
    "seed", "dataset", "dataset_dir", "result_dir", "preprocess_dir",
    "result_root", "output_dir", "cache_dir", "seed_summary_file",
})


class ResultValidationError(ValueError):
    """Missing, partial, inconsistent or incorrectly identified seed results."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ResultValidationError(message)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ResultValidationError(f"Cannot read {path}: {error}") from error
    _require(isinstance(value, dict), f"Expected a JSON object: {path}")
    return value


def _finite_number(value: Any, label: str, unit_interval: bool = True) -> float:
    _require(not isinstance(value, bool) and isinstance(value, (int, float)),
             f"{label} must be a numeric value, received {value!r}")
    number = float(value)
    _require(math.isfinite(number), f"{label} is non-finite")
    if unit_interval:
        _require(0.0 <= number <= 1.0, f"{label} is outside [0,1]: {number}")
    return number


def _parse_fold_list(text: str, label: str, source: Path, epochs: bool = False) -> list:
    expression = rf"(?m)^[ \t]*{re.escape(label)}[ \t]+(\[[^\r\n]*\])[ \t]*$"
    matches = list(re.finditer(expression, text))
    _require(len(matches) == 1, f"Expected exactly one five-fold '{label}' list in {source}; found {len(matches)}")
    try:
        values = ast.literal_eval(matches[0].group(1))
    except (ValueError, SyntaxError) as error:
        raise ResultValidationError(f"Invalid '{label}' list in {source}") from error
    _require(isinstance(values, (list, tuple)) and len(values) == 5,
             f"'{label}' must contain exactly five folds in {source}")
    if epochs:
        _require(all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in values),
                 f"Best epochs must be five positive integers in {source}")
        return list(values)
    return [_finite_number(value, f"{source.name} {label} fold {index}")
            for index, value in enumerate(values, 1)]


def _check_printed_summary(text: str, label: str, values: list, source: Path, epochs: bool = False) -> None:
    expression = (rf"(?m)^[ \t]*{re.escape(label)} mean:[ \t]*([0-9.eE+-]+),"
                  r"[ \t]*standard deviation:[ \t]*([0-9.eE+-]+)[ \t]*$")
    matches = list(re.finditer(expression, text))
    _require(len(matches) == 1, f"Expected one mean/SD summary for '{label}' in {source}")
    recorded = [float(matches[0].group(1)), float(matches[0].group(2))]
    _require(all(math.isfinite(value) for value in recorded), f"Non-finite printed summary in {source}")
    expected = [statistics.mean(values), statistics.pstdev(values)]
    # Fold scores and original summaries are both printed with four decimals.
    # Their accumulated rounding error can reach 1e-4; epoch lists are exact.
    tolerance = 0.000051 if epochs else 0.000101
    _require(all(abs(actual - calculated) <= tolerance for actual, calculated in zip(recorded, expected)),
             f"Printed '{label}' mean/SD conflicts with the five-fold values in {source}: {recorded} vs {expected}")


def _test_metrics(text: str, source: Path) -> dict[str, list[float]]:
    values = {metric: _parse_fold_list(text, METRIC_LABELS[metric], source) for metric in METRICS}
    for metric in METRICS:
        _check_printed_summary(text, SUMMARY_LABELS[metric], values[metric], source)
    return values


def _runner_state(seed_dir: Path, require_complete: bool = False) -> dict | None:
    path = seed_dir / "runner_state.json"
    if not path.is_file():
        return None
    state = _read_json(path)
    status = state.get("status")
    allowed = {"completed"} if require_complete else {"validating", "completed"}
    _require(status in allowed, f"{path} has status={status!r}; expected {sorted(allowed)}")
    if state.get("return_code") is not None:
        _require(state["return_code"] == 0, f"Nonzero child return code in {path}")
    return state


def _check_configuration(config: dict, dataset: int, seed: int, seed_dir: Path, source: Path) -> None:
    parameters = config.get("parameters", config.get("args", {}))
    _require(isinstance(parameters, dict), f"Configuration parameters must be an object in {source}")
    seed_fields = [value for value in (config.get("seed"), parameters.get("seed")) if value is not None]
    _require(seed_fields, f"No recorded seed in {source}")
    _require(all(isinstance(value, int) and not isinstance(value, bool) and value == seed for value in seed_fields),
             f"Recorded seed does not match dataset{dataset}/seed_{seed}: {source}")
    for value in (config.get("dataset"), parameters.get("dataset")):
        if value is not None:
            _require(value == dataset, f"Recorded dataset does not match dataset{dataset}: {source}")
    dataset_dir = config.get("dataset_dir", parameters.get("dataset_dir"))
    if dataset_dir:
        match = re.fullmatch(r"Dataset([123])", Path(dataset_dir).name, flags=re.IGNORECASE)
        if match:
            _require(int(match.group(1)) == dataset, f"Configuration points to another dataset: {source}")
    if config.get("result_dir"):
        _require(Path(config["result_dir"]).expanduser().resolve() == seed_dir.resolve(),
                 f"Configuration actual result_dir does not match the seed directory: {source}")
    if parameters.get("k_folds") is not None:
        _require(parameters["k_folds"] == 5, f"Configuration does not describe five folds: {source}")


def _shared_configuration(records: list[dict]) -> dict:
    """Reject mixing training/model settings across seeds or datasets."""
    signatures = []
    for record in records:
        config = record["configuration"]
        parameters = config.get("parameters", config.get("args", {}))
        actual = {name: value for name, value in parameters.items()
                  if name not in NON_COMPARABLE_PARAMETER_FIELDS}
        _require(bool(actual),
                 f"No comparable training/model parameters were recorded for dataset{record['dataset']}/seed_{record['seed']}")
        try:
            signature = json.dumps(actual, sort_keys=True, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ResultValidationError(f"Invalid model/training configuration in dataset{record['dataset']}/seed_{record['seed']}: {error}") from error
        signatures.append((record, actual, signature))
    baseline_record, baseline, baseline_signature = signatures[0]
    for record, parameters, signature in signatures[1:]:
        if signature != baseline_signature:
            differences = {name: {"baseline": baseline.get(name, "<absent>"),
                                  "received": parameters.get(name, "<absent>")}
                           for name in sorted(set(baseline) | set(parameters))
                           if baseline.get(name, object()) != parameters.get(name, object())}
            raise ResultValidationError(
                f"Training/model parameters differ between dataset{baseline_record['dataset']}/seed_{baseline_record['seed']} "
                f"and dataset{record['dataset']}/seed_{record['seed']}; cross-seed aggregation refused: {differences}")
    return {"all_requested_runs_match": True,
            "excluded_parameter_fields": sorted(NON_COMPARABLE_PARAMETER_FIELDS),
            "shared_training_and_model_parameters": baseline,
            "shared_parameters_sha256": hashlib.sha256(baseline_signature.encode("utf-8")).hexdigest()}


def _ragged_csv(path: Path) -> list[list[float]]:
    """Read five row-wise curves written by pandas.DataFrame(...).to_csv(index=False)."""
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.reader(stream))
    except OSError as error:
        raise ResultValidationError(f"Cannot read {path}: {error}") from error
    _require(len(rows) == 6, f"Expected one header and exactly five curve rows in {path}; found {max(0, len(rows) - 1)}")
    _require(len(rows[0]) >= 2 and rows[0] == [str(index) for index in range(len(rows[0]))],
             f"Unexpected pandas curve CSV header in {path}")
    curves = []
    for fold, row in enumerate(rows[1:], 1):
        _require(len(row) == len(rows[0]), f"Ragged CSV row width does not match its header in {path}, fold {fold}")
        values, padding_started = [], False
        for entry in row:
            token = entry.strip()
            if token == "":
                padding_started = True
                continue
            _require(not padding_started, f"Interior missing curve coordinate in {path}, fold {fold}")
            try:
                numeric = float(token)
            except ValueError as error:
                raise ResultValidationError(f"Invalid curve coordinate in {path}, fold {fold}: {token!r}") from error
            values.append(_finite_number(numeric, f"{path.name} fold {fold}"))
        _require(len(values) >= 2, f"Incomplete curve in {path}, fold {fold}")
        curves.append(values)
    return curves


def _area(x: Iterable[float], y: Iterable[float]) -> float:
    x, y = list(x), list(y)
    return abs(sum((x[index + 1] - x[index]) * (y[index + 1] + y[index]) / 2.0
                   for index in range(len(x) - 1)))


def _validate_curves(curves: dict, test_folds: dict, seed_dir: Path) -> dict:
    measured = {"AUC": [], "AUPR": []}
    for fold in range(5):
        fpr, tpr = curves["fpr"][fold], curves["tpr"][fold]
        recall, precision = curves["recall"][fold], curves["precision"][fold]
        _require(len(fpr) == len(tpr), f"ROC coordinate counts disagree: {seed_dir}, fold {fold + 1}")
        _require(len(recall) == len(precision), f"PR coordinate counts disagree: {seed_dir}, fold {fold + 1}")
        _require(all(a <= b for a, b in zip(fpr, fpr[1:])) and all(a <= b for a, b in zip(tpr, tpr[1:])),
                 f"ROC coordinates must be nondecreasing: {seed_dir}, fold {fold + 1}")
        _require(all(a >= b for a, b in zip(recall, recall[1:])),
                 f"PR recall must be nonincreasing: {seed_dir}, fold {fold + 1}")
        _require(abs(fpr[0]) < 1e-10 and abs(tpr[0]) < 1e-10
                 and abs(fpr[-1] - 1) < 1e-10 and abs(tpr[-1] - 1) < 1e-10,
                 f"Unexpected ROC endpoints: {seed_dir}, fold {fold + 1}")
        _require(abs(recall[0] - 1) < 1e-10 and abs(recall[-1]) < 1e-10 and abs(precision[-1] - 1) < 1e-10,
                 f"Unexpected sklearn PR endpoints: {seed_dir}, fold {fold + 1}")
        for metric, x, y in (("AUC", fpr, tpr), ("AUPR", recall, precision)):
            area = _area(x, y)
            _require(abs(area - test_folds[metric][fold]) <= 0.000101,
                     f"Raw curve area and recorded {metric} disagree in {seed_dir}, fold {fold + 1}: {area} vs {test_folds[metric][fold]}")
            measured[metric].append(area)
    return measured


def load_seed_result(result_root, dataset: int, seed: int) -> dict:
    """Read one complete seed without writing anything or importing training.

    A runner may mark a finished child as ``validating`` before calling this
    function; failed/running/interrupted states are rejected. Aggregation later
    requires any existing runner state to be ``completed``. Legacy complete
    scientific outputs without a runner state remain readable.
    """
    _require(isinstance(dataset, int) and not isinstance(dataset, bool) and dataset in (1, 2, 3), "dataset must be 1, 2 or 3")
    _require(isinstance(seed, int) and not isinstance(seed, bool), "seed must be an integer")
    result_root = Path(result_root).expanduser().resolve()
    seed_dir = result_root / f"dataset{dataset}" / f"seed_{seed}"
    paths = {"metrics": seed_dir / "metrics.csv", "summary": result_root / f"dataset{dataset}" / f"seed_{seed}.txt",
             "config": seed_dir / "experiment_config.json"}
    paths.update({name: seed_dir / name for name in REQUIRED_CURVES})
    missing = [str(path) for path in paths.values() if not path.is_file()]
    _require(not missing, "Seed result is incomplete; missing: " + "; ".join(missing))
    state = _runner_state(seed_dir)
    config = _read_json(paths["config"])
    _check_configuration(config, dataset, seed, seed_dir, paths["config"])
    try:
        metrics_text = paths["metrics"].read_text(encoding="utf-8-sig")
        summary_text = paths["summary"].read_text(encoding="utf-8-sig")
    except OSError as error:
        raise ResultValidationError(f"Cannot read seed metrics/summary in {seed_dir}: {error}") from error
    seed_match = re.findall(r"(?m)^[ \t]*seed[ \t]*=[ \t]*(-?\d+)[ \t]*$", summary_text)
    _require(len(seed_match) == 1 and int(seed_match[0]) == seed, f"Summary seed does not match seed_{seed}: {paths['summary']}")
    args_seed = re.search(r"(?m)^args[ \t]+Namespace\([^\r\n]*?\bseed=(-?\d+)", summary_text)
    if args_seed:
        _require(int(args_seed.group(1)) == seed, f"Summary args.seed conflicts with its path: {paths['summary']}")
    test_folds = _test_metrics(metrics_text, paths["metrics"])
    _require(_test_metrics(summary_text, paths["summary"]) == test_folds,
             f"The independent seed summary and metrics.csv contain different test lists: {seed_dir}")
    best_epochs = _parse_fold_list(summary_text, "Best epoch", paths["summary"], epochs=True)
    parameters = config.get("parameters", config.get("args", {}))
    if parameters.get("epochs") is not None:
        budget = parameters["epochs"]
        _require(isinstance(budget, int) and not isinstance(budget, bool) and budget > 0
                 and max(best_epochs) <= budget,
                 f"Selected best epoch exceeds or conflicts with the recorded training budget in {paths['config']}")
    validation_folds = {"AUC": _parse_fold_list(summary_text, "Inner Val AUC", paths["summary"]),
                        "AUPR": _parse_fold_list(summary_text, "Inner Val PRC", paths["summary"])}
    _check_printed_summary(summary_text, "Best epoch", best_epochs, paths["summary"], epochs=True)
    _check_printed_summary(summary_text, "Inner Val AUC", validation_folds["AUC"], paths["summary"])
    _check_printed_summary(summary_text, "Inner Val PRC", validation_folds["AUPR"], paths["summary"])
    fold_lines = re.findall(r"(?m)^Fold (\d+): Best epoch (\d+), Inner Val AUC: ([0-9.]+), Inner Val PRC: ([0-9.]+)[ \t]*$", summary_text)
    _require(len(fold_lines) == 5 and [int(row[0]) for row in fold_lines] == [1, 2, 3, 4, 5],
             f"Summary must include five ordered validation fold records: {paths['summary']}")
    for index, (_, epoch, auc, aupr) in enumerate(fold_lines):
        _require(int(epoch) == best_epochs[index] and abs(float(auc) - validation_folds["AUC"][index]) <= 1e-10
                 and abs(float(aupr) - validation_folds["AUPR"][index]) <= 1e-10,
                 f"Summary fold record disagrees with its validation lists: {paths['summary']}, fold {index + 1}")
    curves = {key: _ragged_csv(paths[filename]) for key, filename in
              (("fpr", "fprs_1.csv"), ("tpr", "tprs_1.csv"), ("recall", "recalls_1.csv"), ("precision", "precisions_1.csv"))}
    curve_areas = _validate_curves(curves, test_folds, seed_dir)
    seed_metrics = {metric: {"mean": statistics.mean(values), "sd_ddof0": statistics.pstdev(values)}
                    for metric, values in test_folds.items()}
    source_paths = {name: str(path) for name, path in paths.items()}
    source_sha256 = {name: _sha256(path) for name, path in paths.items()}
    if state is not None:
        source_paths["runner_state"] = str(seed_dir / "runner_state.json")
        source_sha256["runner_state"] = _sha256(seed_dir / "runner_state.json")
    return {"dataset": dataset, "seed": seed, "test_folds": test_folds,
            "validation_folds": validation_folds, "best_epochs": best_epochs,
            "seed_metrics": seed_metrics, "curves": curves, "raw_curve_areas": curve_areas,
            "source_paths": source_paths, "source_sha256": source_sha256,
            "configuration": config, "runner_state": state, "summary_text": summary_text,
            "complete_five_folds": True}


def _interpolate_seed(record: dict, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    curves = record["curves"]
    roc = [np.interp(grid, curves["fpr"][fold], curves["tpr"][fold]) for fold in range(5)]
    for values in roc:
        values[0] = 0.0
    mean_roc = np.mean(roc, axis=0)
    mean_roc[-1] = 1.0
    pr = [np.interp(1.0 - grid, 1.0 - np.asarray(curves["recall"][fold]), curves["precision"][fold])
          for fold in range(5)]
    for values in pr:
        values[0] = 1.0
    mean_pr = np.mean(pr, axis=0)
    mean_pr[-1] = 0.0
    return mean_roc, mean_pr


def _csv_content(rows: list[dict], fields: list[str] | None = None) -> str:
    _require(bool(rows), "Cannot serialize an empty summary table")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fields or list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _atomic_text(path: Path, text: str, bom: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8-sig" if bom else "utf-8")
    temporary.replace(path)


def _summary_text(dataset: int, records: list[dict], summary: dict) -> str:
    seeds = [record["seed"] for record in records]
    lines = [f"Dataset {dataset}", f"Seeds: {seeds}", "Five test folds per seed.",
             "Within each seed: arithmetic five-fold mean and population SD (ddof=0).",
             "Across seeds: mean of seed-level five-fold means and sample SD (ddof=1).",
             "Fifteen fold values are not pooled to estimate the reported across-seed SD.", ""]
    for record in records:
        lines.append(f"seed={record['seed']}")
        for metric in METRICS:
            item = record["seed_metrics"][metric]
            lines.append(f"  {metric}: {item['mean']:.6f} +/- {item['sd_ddof0']:.6f} (five-fold SD)")
        lines.append(f"  Best epochs: {record['best_epochs']}")
        lines.append(f"  Validation AUC: {record['validation_folds']['AUC']}")
        lines.append(f"  Validation AUPR: {record['validation_folds']['AUPR']}")
        lines.append("")
    lines.append(f"Across {len(seeds)} seeds (SD between seed means):")
    for metric in METRICS:
        item = summary["metric_summaries"][metric]
        lines.append(f"{metric}: {item['mean']:.6f} +/- {item['sd_ddof1']:.6f}")
    lines.extend(["", "Curve legend values use these recorded metric means, not the integral of a mean curve.", ""])
    return "\n".join(lines)


def aggregate_results(result_root, datasets, seeds, grid_points: int = 1001, plot_data_dir=None) -> dict:
    """Validate every requested input, then write auditable metric/curve summaries.

    ``datasets`` and ``seeds`` must be distinct; at least two seeds are needed
    for an across-seed sample SD. For the requested three-seed run, all nine
    complete seed runs are required. Nothing is inferred from partial runs.
    """
    result_root = Path(result_root).expanduser().resolve()
    datasets, seeds = list(datasets), list(seeds)
    _require(bool(datasets) and len(set(datasets)) == len(datasets), "datasets must be nonempty and distinct")
    _require(len(seeds) >= 2 and len(set(seeds)) == len(seeds), "At least two distinct seeds are required for sample SD")
    _require(isinstance(grid_points, int) and not isinstance(grid_points, bool) and grid_points >= 2,
             "grid_points must be an integer of at least two")
    plot_dir = Path(plot_data_dir).expanduser().resolve() if plot_data_dir is not None else result_root / "plot_data"
    # Complete scientific and runner-state validation precedes all output writes.
    records = [load_seed_result(result_root, dataset, seed) for dataset in datasets for seed in seeds]
    for record in records:
        _runner_state(result_root / f"dataset{record['dataset']}" / f"seed_{record['seed']}", require_complete=True)
    shared_configuration = _shared_configuration(records)
    fold_rows, seed_rows, dataset_rows, long_rows = [], [], [], []
    summaries, contents, all_texts = [], {}, []
    grid = np.linspace(0.0, 1.0, grid_points)
    for record in records:
        dataset, seed = record["dataset"], record["seed"]
        for fold in range(5):
            row = {"dataset": dataset, "seed": seed, "fold": fold + 1,
                   "Best_epoch": record["best_epochs"][fold],
                   "Validation_AUC": record["validation_folds"]["AUC"][fold],
                   "Validation_AUPR": record["validation_folds"]["AUPR"][fold]}
            row.update({metric: record["test_folds"][metric][fold] for metric in METRICS})
            fold_rows.append(row)
            for metric in METRICS:
                long_rows.append({"dataset": dataset, "seed": seed, "fold": fold + 1, "split": "test",
                                  "metric": metric, "level": "fold", "mean": row[metric], "sd": "",
                                  "sd_ddof": "", "n_units": 1, "unit_definition": "one held-out fold"})
        row = {"dataset": dataset, "seed": seed, "n_folds": 5}
        for metric, item in record["seed_metrics"].items():
            row[f"{metric}_mean"] = item["mean"]
            row[f"{metric}_fold_SD_ddof0"] = item["sd_ddof0"]
            long_rows.append({"dataset": dataset, "seed": seed, "fold": "", "split": "test",
                              "metric": metric, "level": "seed", "mean": item["mean"], "sd": item["sd_ddof0"],
                              "sd_ddof": 0, "n_units": 5, "unit_definition": "five held-out folds within one seed"})
        for metric in ("AUC", "AUPR"):
            row[f"Validation_{metric}_mean"] = statistics.mean(record["validation_folds"][metric])
            row[f"Validation_{metric}_fold_SD_ddof0"] = statistics.pstdev(record["validation_folds"][metric])
        row["Best_epoch_mean"] = statistics.mean(record["best_epochs"])
        row["Best_epoch_fold_SD_ddof0"] = statistics.pstdev(record["best_epochs"])
        seed_rows.append(row)
    for dataset in datasets:
        chosen = [record for record in records if record["dataset"] == dataset]
        metric_summaries = {metric: {"mean": statistics.mean(record["seed_metrics"][metric]["mean"] for record in chosen),
                                      "sd_ddof1": statistics.stdev(record["seed_metrics"][metric]["mean"] for record in chosen),
                                      "seed_means": [record["seed_metrics"][metric]["mean"] for record in chosen]}
                            for metric in METRICS}
        summary = {"dataset": dataset, "seeds": seeds, "n_seeds": len(seeds), "n_folds_per_seed": 5,
                   "metric_summaries": metric_summaries}
        row = {"dataset": dataset, "n_seeds": len(seeds), "n_folds_per_seed": 5}
        mean_rows = []
        for metric, item in metric_summaries.items():
            row[f"{metric}_mean"] = item["mean"]
            row[f"{metric}_seed_SD_ddof1"] = item["sd_ddof1"]
            mean_row = {"metric": metric, "mean": item["mean"], "seed_SD_ddof1": item["sd_ddof1"],
                        "n_seeds": len(seeds), "n_folds_per_seed": 5}
            for record in chosen:
                mean_row[f"seed_{record['seed']}_mean"] = record["seed_metrics"][metric]["mean"]
                mean_row[f"seed_{record['seed']}_fold_SD_ddof0"] = record["seed_metrics"][metric]["sd_ddof0"]
            mean_rows.append(mean_row)
            long_rows.append({"dataset": dataset, "seed": "", "fold": "", "split": "test",
                              "metric": metric, "level": "dataset", "mean": item["mean"], "sd": item["sd_ddof1"],
                              "sd_ddof": 1, "n_units": len(seeds), "unit_definition": "seed-level five-fold means"})
        for metric in ("AUC", "AUPR"):
            values = [statistics.mean(record["validation_folds"][metric]) for record in chosen]
            row[f"Validation_{metric}_mean"] = statistics.mean(values)
            row[f"Validation_{metric}_seed_SD_ddof1"] = statistics.stdev(values)
        dataset_rows.append(row)
        seed_curves = [_interpolate_seed(record, grid) for record in chosen]
        curve_integrals = {}
        for kind, coordinate, quantity, metric, array_index in (
                ("roc", "FPR", "TPR", "AUC", 0), ("pr", "Recall", "Precision", "AUPR", 1)):
            arrays = np.stack([curves[array_index] for curves in seed_curves])
            mean_curve = np.mean(arrays, axis=0)
            sd_curve = np.std(arrays, axis=0, ddof=1)
            lower, upper = np.clip(mean_curve - sd_curve, 0.0, 1.0), np.clip(mean_curve + sd_curve, 0.0, 1.0)
            curve_rows = []
            for index, x in enumerate(grid):
                item = {coordinate: float(x)}
                item.update({f"seed_{seed}_{quantity}": float(arrays[seed_index, index]) for seed_index, seed in enumerate(seeds)})
                item.update({f"{quantity}_mean": float(mean_curve[index]), f"{quantity}_seed_SD_ddof1": float(sd_curve[index]),
                             f"{quantity}_lower_1SD_clipped": float(lower[index]), f"{quantity}_upper_1SD_clipped": float(upper[index]),
                             f"{metric}_mean": metric_summaries[metric]["mean"], f"{metric}_seed_SD_ddof1": metric_summaries[metric]["sd_ddof1"]})
                curve_rows.append(item)
            contents[plot_dir / f"dataset{dataset}_{kind}.csv"] = (_csv_content(curve_rows), True)
            curve_integrals[kind] = {"mean_curve_area": _area(grid, mean_curve),
                                     "recorded_metric_mean": metric_summaries[metric]["mean"],
                                     "recorded_metric_seed_SD_ddof1": metric_summaries[metric]["sd_ddof1"],
                                     "seed_mean_curve_areas": [_area(grid, values) for values in arrays]}
        summary["curve_integrals_not_legend_metrics"] = curve_integrals
        summaries.append(summary)
        summary_text = _summary_text(dataset, chosen, summary)
        summary_name = "three_seed_summary.txt" if len(seeds) == 3 else "multi_seed_summary.txt"
        contents[result_root / f"dataset{dataset}" / summary_name] = (summary_text, False)
        contents[result_root / f"dataset{dataset}" / "mean_metrics.csv"] = (_csv_content(mean_rows), True)
        all_texts.append(summary_text)
    contents[result_root / "fold_metrics.csv"] = (_csv_content(fold_rows), True)
    contents[result_root / "seed_metrics.csv"] = (_csv_content(seed_rows), True)
    contents[result_root / "dataset_metrics.csv"] = (_csv_content(dataset_rows), True)
    contents[result_root / "plot_metrics_long.csv"] = (_csv_content(long_rows), True)
    contents[result_root / "all_results.txt"] = ("\n".join(all_texts), False)
    definitions = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "complete": True,
        "test_fixture_only": any(record["configuration"].get("test_fixture_only") is True
                                 or record["configuration"].get("synthetic_smoke_only") is True for record in records),
        "datasets": datasets, "seeds": seeds, "completed_seed_runs": len(records),
        "n_folds_per_seed": 5, "metric_unit": "fraction on [0,1]",
        "within_seed": "mean and population SD across five test folds, ddof=0",
        "across_seeds": "mean and sample SD of the seed-level five-fold means, ddof=1; fold results are not pooled as independent replicates",
        "curve_statistics": "interpolate each fold on one grid, average five folds within a seed, then mean and sample SD across seed curves; clipped +/-1 SD bands are not confidence intervals",
        "roc_rule": "np.interp(grid, fold_fpr, fold_tpr); each fold's first interpolated TPR=0; each seed mean's last TPR=1",
        "pr_rule": "np.interp(1-grid, 1-fold_recall, fold_precision); each fold's first interpolated precision=1; each seed mean's last precision=0",
        "grid_points": grid_points, "endpoint_rules_source": "Original GTCC-MDA utils.py plotting functions, retained deliberately",
        "legend_rule": "Use recorded AUC/AUPR means and between-seed sample SD; never substitute the integral of an averaged curve",
        "curve_area_precision_note": "Recorded fold metrics are rounded in the original text. Raw curve area is validated within accumulated four-decimal rounding tolerance; mean-curve areas may differ due to interpolation and endpoint rules.",
        "row_counts": {"fold_metrics": len(fold_rows), "seed_metrics": len(seed_rows), "dataset_metrics": len(dataset_rows), "plot_metrics_long": len(long_rows)},
        "source_provenance": [{"dataset": record["dataset"], "seed": record["seed"],
                                "source_paths": record["source_paths"], "source_sha256": record["source_sha256"],
                                "raw_curve_areas": record["raw_curve_areas"]} for record in records],
        "dataset_summaries": summaries,
        "configuration_comparison": shared_configuration,
        "actual_configurations": [{"dataset": record["dataset"], "seed": record["seed"],
                                   "parameters": record["configuration"].get("parameters", record["configuration"].get("args", {})),
                                   "configuration_source": record["source_paths"]["config"],
                                   "configuration_sha256": record["source_sha256"]["config"]}
                                  for record in records],
    }
    metadata_path = result_root / "aggregation_metadata.json"
    contents[metadata_path] = (json.dumps(definitions, ensure_ascii=False, indent=2, allow_nan=False) + "\n", False)
    # All math and JSON serialization above also complete before the first write.
    for path, (text, bom) in contents.items():
        _atomic_text(path, text, bom)
    return {"complete": True, "test_fixture_only": definitions["test_fixture_only"],
            "datasets": summaries, "seeds": seeds, "n_seed_runs": len(records),
            "output_paths": [str(path) for path in contents], "all_results_path": str(result_root / "all_results.txt"),
            "metadata_path": str(metadata_path), "plot_data_dir": str(plot_dir), "row_counts": definitions["row_counts"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--result-root", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--datasets", type=int, nargs="+", default=[1, 2, 3], choices=(1, 2, 3))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2024, 3407])
    parser.add_argument("--grid-points", type=int, default=1001)
    options = parser.parse_args(argv)
    report = aggregate_results(options.result_root, options.datasets, options.seeds, options.grid_points)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

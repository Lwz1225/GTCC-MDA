"""Export two-column seed-averaged curves and draw ROC/PR figures.

Reads completed real results only. No training module is imported, no models
are run, and no seed or aggregate inputs are overwritten. The mean curve is
already calculated by result_aggregation.py: five-fold mean within each seed,
then the arithmetic mean across seeds. AUC/AUPR legend values remain
the recorded mean scores, rather than the area under the averaged curve.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path

import matplotlib
import numpy as np


HERE = Path(__file__).resolve().parent
MEAN_COLOR = "#7A5195"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_curve(path, kind, seeds):
    x_name, y_name, metric = ("FPR", "TPR", "AUC") if kind == "roc" else ("Recall", "Precision", "AUPR")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        rows = list(reader)
    required = [x_name, f"{y_name}_mean", f"{y_name}_seed_SD_ddof1",
                f"{y_name}_lower_1SD_clipped", f"{y_name}_upper_1SD_clipped",
                f"{metric}_mean", f"{metric}_seed_SD_ddof1",
                *[f"seed_{seed}_{y_name}" for seed in seeds]]
    require(set(required).issubset(fields), f"Missing curve columns in {path}")
    require(len(rows) >= 2, f"Missing curve coordinates in {path}")
    arrays = {field: np.asarray([float(row[field]) for row in rows]) for field in required}
    require(all(np.all(np.isfinite(values)) for values in arrays.values()), f"Non-finite values in {path}")
    x, mean = arrays[x_name], arrays[f"{y_name}_mean"]
    sd = arrays[f"{y_name}_seed_SD_ddof1"]
    lower, upper = arrays[f"{y_name}_lower_1SD_clipped"], arrays[f"{y_name}_upper_1SD_clipped"]
    require(np.all(np.diff(x) > 0) and np.isclose(x[0], 0) and np.isclose(x[-1], 1),
            f"Curve grid must increase from 0 to 1: {path}")
    seed_values = np.stack([arrays[f"seed_{seed}_{y_name}"] for seed in seeds])
    require(np.all((seed_values >= 0) & (seed_values <= 1)), f"Seed curve outside [0,1]: {path}")
    require(np.allclose(mean, seed_values.mean(axis=0), rtol=0, atol=1e-12),
            f"Saved mean disagrees with the seed curves: {path}")
    require(np.allclose(sd, seed_values.std(axis=0, ddof=1), rtol=0, atol=1e-12),
            f"Saved SD disagrees with the seed curves: {path}")
    require(np.allclose(lower, np.clip(mean - sd, 0, 1), rtol=0, atol=1e-12)
            and np.allclose(upper, np.clip(mean + sd, 0, 1), rtol=0, atol=1e-12),
            f"Saved uncertainty bounds disagree with mean +/- SD: {path}")
    metric_mean, metric_sd = arrays[f"{metric}_mean"], arrays[f"{metric}_seed_SD_ddof1"]
    require(np.all(metric_mean == metric_mean[0]) and np.all(metric_sd == metric_sd[0]),
            f"Legend scores change between curve rows: {path}")
    require(0 <= metric_mean[0] <= 1 and metric_sd[0] >= 0, f"Invalid legend scores: {path}")
    return {"source": path, "source_sha256": sha256(path), "x_name": x_name,
            "y_name": y_name, "metric": metric, "x": x, "mean": mean,
            "sd": sd, "lower": lower, "upper": upper,
            "metric_mean": float(metric_mean[0]), "metric_sd": float(metric_sd[0])}


def load_inputs(root, datasets, plot_data_dir=None):
    metadata_path = root / "aggregation_metadata.json"
    metadata = read_json(metadata_path)
    require(metadata.get("complete") is True, "The requested seed experiments are not fully aggregated")
    require(not metadata.get("test_fixture_only"), "Synthetic fixture results cannot be used for these figures")
    seeds = metadata.get("seeds", [])
    require(len(seeds) >= 2 and len(set(seeds)) == len(seeds)
            and all(isinstance(seed, int) and not isinstance(seed, bool) for seed in seeds),
            "Expected complete results for at least two distinct integer seeds")
    available = metadata.get("datasets", [])
    require(set(datasets).issubset(available), "A requested dataset is missing from the aggregate")
    require(metadata.get("n_folds_per_seed") == 5
            and metadata.get("completed_seed_runs") == len(available) * len(seeds),
            "Aggregate does not contain all five-fold seed runs")
    status_path = root / "batch_status.json"
    if status_path.exists():
        status = read_json(status_path)
        require(status.get("status") == "completed" and status.get("aggregate_valid") is True,
                "The latest batch is incomplete or its aggregates are invalid; finish it before plotting")
        require(set(status.get("seeds", [])) == set(seeds)
                and set(status.get("datasets", [])) == set(available),
                "Batch status and aggregate refer to different experiments")
    # Read all selected inputs before writing anything; retain existing averages.
    plot_dir = Path(plot_data_dir).expanduser().resolve() if plot_data_dir is not None else root / "plot_data"
    records = {}
    summaries = {item["dataset"]: item for item in metadata["dataset_summaries"]}
    for dataset in datasets:
        records[dataset] = {}
        for kind in ("roc", "pr"):
            path = plot_dir / f"dataset{dataset}_{kind}.csv"
            curve = read_curve(path, kind, seeds)
            require(len(curve["x"]) == metadata["grid_points"], f"Unexpected curve point count: {path}")
            item = summaries[dataset]["metric_summaries"][curve["metric"]]
            require(np.isclose(curve["metric_mean"], item["mean"], atol=1e-12, rtol=0)
                    and np.isclose(curve["metric_sd"], item["sd_ddof1"], atol=1e-12, rtol=0),
                    f"Curve legend scores and aggregate metadata disagree: {path}")
            records[dataset][kind] = curve
        for seed in seeds:
            state_path = root / f"dataset{dataset}" / f"seed_{seed}" / "runner_state.json"
            if state_path.exists():
                state = read_json(state_path)
                require(state.get("status") == "completed" and state.get("return_code") == 0,
                        f"An individual seed is not complete: {state_path}")
    for dataset in datasets:
        for kind in ("roc", "pr"):
            require(np.array_equal(records[dataset][kind]["x"], records[datasets[0]][kind]["x"]),
                    "All selected datasets must use the same interpolation grid")
    return metadata, records


def write_csv(path, columns):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(zip(*columns.values()))
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(stream.getvalue(), encoding="utf-8-sig")
    temporary.replace(path)


def set_style(plt):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
        "legend.fontsize": 7, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })


def draw_panel(ax, curve, dataset, show_band):
    x, y = curve["x"], curve["mean"]
    label = f"Mean ({curve['metric']} = {curve['metric_mean']:.4f} ± {curve['metric_sd']:.4f})"
    ax.plot(x, y, color=MEAN_COLOR, linewidth=1.5, label=label, zorder=3)
    if show_band:
        ax.fill_between(x, curve["lower"], curve["upper"], color=MEAN_COLOR, alpha=0.17,
                        linewidth=0, label="±1 SD across seeds", zorder=2)
    is_roc = curve["metric"] == "AUC"
    if is_roc:
        ax.plot([0, 1], [0, 1], color="#9A9A9A", linestyle="--", linewidth=0.7, zorder=1)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False positive rate" if is_roc else "Recall",
           ylabel="True positive rate" if is_roc else "Precision",
           title=f"Dataset {dataset}: {'ROC' if is_roc else 'PR'}")
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower right" if is_roc else "lower left", frameon=False)
    ax.tick_params(direction="out")
    ax.grid(False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--plot-data-dir", type=Path, default=None,
                        help="read curve CSV files from this directory instead of results/plot_data")
    parser.add_argument("--datasets", type=int, nargs="+", choices=(1, 2, 3), default=[1, 2, 3])
    parser.add_argument("--no-band", action="store_true", help="draw only the mean curves, without the SD bands")
    parser.add_argument("--show", action="store_true", help="open figures after saving, using the current graphical backend")
    args = parser.parse_args(argv)
    require(len(set(args.datasets)) == len(args.datasets), "Datasets must not repeat")
    root = args.results_dir.expanduser().resolve()
    metadata, records = load_inputs(root, args.datasets, args.plot_data_dir)
    # PNG is the preview; PDF/SVG retain editable text. No training is involved.
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    set_style(plt)
    output = root / "mean_curves"
    output.mkdir(exist_ok=True)
    outputs = []
    for dataset, curves in records.items():
        for kind, curve in curves.items():
            path = output / f"dataset{dataset}_mean_{kind}.csv"
            write_csv(path, {curve["x_name"]: curve["x"], curve["y_name"]: curve["mean"]})
            outputs.append(path)
        # 183 x 89 mm at the exported physical size.
        fig, axes = plt.subplots(1, 2, figsize=(7.2047244094, 3.5039370079), layout="constrained")
        for label, ax, kind in zip(("a", "b"), axes, ("roc", "pr")):
            draw_panel(ax, curves[kind], dataset, show_band=not args.no_band)
            ax.text(-0.15, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=10)
        for extension in (".png", ".pdf", ".svg"):
            path = output / f"dataset{dataset}_mean_roc_pr{extension}"
            fig.savefig(path, dpi=600, facecolor="white")
            outputs.append(path)
        if not args.show:
            plt.close(fig)
    for kind in ("roc", "pr"):
        first = records[args.datasets[0]][kind]
        columns = {first["x_name"]: first["x"]}
        columns.update({f"Dataset{dataset}_{first['y_name']}": records[dataset][kind]["mean"]
                        for dataset in args.datasets})
        path = output / f"mean_{kind}_curves.csv"
        write_csv(path, columns)
        outputs.append(path)
    n_seeds = len(metadata["seeds"])
    note = (f"{n_seeds}-seed average ROC and PR curves\n\n"
            f"Seeds: {', '.join(map(str, metadata['seeds']))}. Five folds per seed.\n"
            f"Each seed curve is the interpolated five-fold mean; the exported curve is the mean of those {n_seeds} seed curves.\n"
            "datasetN_mean_roc.csv: FPR,TPR (two columns, mean coordinates only).\n"
            "datasetN_mean_pr.csv: Recall,Precision (two columns, mean coordinates only).\n"
            "mean_roc_curves.csv and mean_pr_curves.csv: common coordinate plus one mean curve for each selected dataset.\n"
            "All coordinates are fractions on [0,1]. No smoothing or point exclusion is applied.\n"
            f"Shading, if shown, is clipped mean +/- 1 sample SD between the {n_seeds} seed curves, not a confidence interval.\n"
            "AUC/AUPR legend scores are means of the recorded seed-level five-fold scores; they are not integrals of mean curves.\n"
            "Original per-seed curves, pointwise SD and bounds remain in the source curve directory; source files are unchanged.\n"
            "No model training was run to produce these exports.\n")
    (output / "README.txt").write_text(note, encoding="utf-8")
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
                "datasets": args.datasets, "seeds": metadata["seeds"], "n_folds_per_seed": 5,
                "n_points": metadata["grid_points"], "training_performed": False,
                "smoothing": False, "excluded_coordinates": 0, "coordinate_unit": "fraction [0,1]",
                "mean_rule": f"five-fold curve mean within each seed, then arithmetic mean of {n_seeds} seed curves",
                "spread_rule": f"pointwise sample SD across {n_seeds} seed curves; ddof=1; clipped +/-1 SD band, not CI",
                "legend_rule": metadata["legend_rule"],
                "source_metadata_sha256": sha256(root / "aggregation_metadata.json"),
                "source_files": [{"dataset": dataset, "kind": kind, "path": str(curve["source"]),
                                  "sha256": curve["source_sha256"], "rows": len(curve["x"])}
                                 for dataset, curves in records.items() for kind, curve in curves.items()],
                "output_files": [str(path) for path in outputs]}
    (output / "mean_curves_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    for path in outputs:
        print(f"Saved: {path}")
    print("Mean curves exported for all selected datasets. No training was run.")
    if args.show:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

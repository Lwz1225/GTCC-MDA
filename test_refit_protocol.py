"""Check score invariance against the original; --smoke runs synthetic short fits."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
OBJECTIVE = "Accuracy"
ORIGINAL = Path(r"E:\论文投稿\第六篇\graphormer-NAG-server-data1\GTCC_MDA_Multi_Seed")


def helper(dataset):
    spec = importlib.util.spec_from_file_location(
        "threshold_metrics", ROOT / "models" / f"dataset{dataset}" / "threshold_metrics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def static_checks():
    rng = np.random.default_rng(17)
    for dataset in (1, 2, 3):
        module = helper(dataset)
        for _ in range(90):
            labels = rng.integers(0, 2, 30)
            labels[0], labels[1] = 0, 1
            scores = np.round(rng.random(30), 2)
            steps = 1000
            unique = np.unique(scores)
            candidates = unique[(len(unique) * np.arange(1, steps) / steps).astype(int)]
            def objective_value(t):
                pred = scores >= t
                tp = np.count_nonzero(pred & (labels == 1))
                fp = np.count_nonzero(pred & (labels == 0))
                fn = np.count_nonzero(~pred & (labels == 1))
                tn = len(labels) - tp - fp - fn
                if OBJECTIVE == "Accuracy":
                    return (tp + tn) / len(labels)
                if OBJECTIVE == "Precision":
                    return tp / (tp + fp) if tp + fp else 0.0
                return tp / (tp + fn)
            assert module.select_metric_threshold(labels, scores, objective=OBJECTIVE) == max(candidates, key=objective_value)
        assert module.metrics_at_threshold([0, 1], [0.5, 0.5], 0.5) == [0.5, 0.5, 1.0, 0.6667]
        assert module.metrics_at_threshold([0, 1], [0.1, 0.2], 0.9) == [0.5, 0.0, 0.0, 0.0]
        old = (ORIGINAL / "models" / f"dataset{dataset}" / "train.py").read_text(encoding="utf-8")
        new = (ROOT / "models" / f"dataset{dataset}" / "train.py").read_text(encoding="utf-8")
        start = "    outer_built = build_fold_inputs("
        stop = "    final_model.eval()"
        assert old[old.index(start):old.index(stop)] == new[new.index(start):new.index(stop)]
        for name in ("set_global_seed", "run_training_step", "build_fold_inputs", "build_model"):
            def node(text):
                return next(x for x in ast.parse(text).body if isinstance(x, ast.FunctionDef) and x.name == name)
            assert ast.dump(node(old)) == ast.dump(node(new)), name
        for name in ("model.py", "layers.py", "utils.py", "metric.py", "snf_similarity_network.py"):
            assert (ORIGINAL / "models" / f"dataset{dataset}" / name).read_bytes() == (
                ROOT / "models" / f"dataset{dataset}" / name).read_bytes()
        tree = ast.parse(new)
        calls = [x for x in ast.walk(tree) if isinstance(x, ast.Call) and isinstance(x.func, ast.Name)]
        select = [x for x in calls if x.func.id == "select_metric_threshold"]
        assert len(select) == 1
        assert [ast.unparse(x) for x in select[0].args] == ["best_validation_labels", "best_validation_scores"]
        assert not any(x.func.id == "get_metrics_fast" and any("outer_" in ast.unparse(y) for y in x.args) for x in calls)
    for path in ROOT.glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    print("PASS: 270 threshold cases; refit blocks, training functions and model/input sources identical", flush=True)


def parse_metrics(path):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        for key in ("Acc", "Pre", "Recall", "F1", "Auc", "Prc"):
            if line.startswith(key + " ["):
                result[key] = ast.literal_eval(line[len(key) + 1:])
    return result


def smoke():
    import pandas as pd
    folder = ROOT / "verification"
    data = folder / "synthetic_inputs"
    data.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(55)
    adjacency = np.zeros((12, 14))
    adjacency.reshape(-1)[rng.choice(adjacency.size, 40, replace=False)] = 1
    pd.DataFrame(adjacency).to_csv(data / "association_matrix.csv", index=False)
    for name, size in (("Drug", 14), ("Metabolite", 12)):
        matrix = rng.random((size, size))
        matrix = (matrix + matrix.T) / 2
        np.fill_diagonal(matrix, 1)
        pd.DataFrame(matrix).to_csv(data / f"{name}_Fingerprint_sim.csv", index=False)
        pd.DataFrame(rng.normal(size=(size, 6))).to_csv(data / f"{name}_mol2vec.csv", index=False)
    report = {"test_data": "synthetic only; not manuscript results", "python": sys.executable,
              "original": str(ORIGINAL), "datasets": []}
    for dataset in (1, 2, 3):
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (ORIGINAL / "models" / f"dataset{dataset}").glob("*.py")}
        for kind, source in (("original", ORIGINAL), ("validation_f1_refit", ROOT)):
            result_root = folder / f"dataset{dataset}" / kind
            command = [
                sys.executable, "-B", "-u", str(source / "models" / f"dataset{dataset}" / "train.py"),
                "--seed", "42", "--epochs", "3", "--k_folds", "2",
                "--dataset_dir", str(data), "--result_dir", str(result_root),
                "--preprocess_dir", str(folder / f"dataset{dataset}" / "cache"),
                "--node_input", "4", "--node_hidden", "8", "--node_output", "4",
                "--ffn_dim", "16", "--n_heads", "2", "--GCNII_layers", "1",
                "--gcn_hidden", "4", "--pe_dim", "2", "--decoder_hidden", "8",
                "--contrast_dim", "4", "--snf_k", "3", "--snf_iterations", "2", "--graph_k", "3"]
            print(f"Synthetic dataset {dataset}: {kind}", flush=True)
            env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="42")
            with (folder / f"dataset{dataset}_{kind}.log").open("w", encoding="utf-8") as log:
                subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        old_dir = folder / f"dataset{dataset}" / "original" / "seed_42"
        new_dir = folder / f"dataset{dataset}" / "validation_f1_refit" / "seed_42"
        read = lambda p: pd.read_csv(p, float_precision="round_trip")
        old = read(old_dir / "branch_contributions.csv")
        new = read(new_dir / "branch_contributions.csv")
        pd.testing.assert_frame_equal(old, new[list(old.columns)], check_exact=True)
        old_metrics = parse_metrics(old_dir / "metrics.csv")
        new_metrics = parse_metrics(new_dir / "metrics.csv")
        assert old_metrics["Auc"] == new_metrics["Auc"]
        assert old_metrics["Prc"] == new_metrics["Prc"]
        pd.testing.assert_frame_equal(read(old_dir / "fusion_weights.csv"), read(new_dir / "fusion_weights.csv"), check_exact=True)
        module = helper(dataset)
        selected = read(new_dir / "classification_thresholds.csv")
        validation = read(new_dir / "validation_predictions.csv")
        for _, row in selected.iterrows():
            fold = int(row.fold)
            val = validation[validation.fold == fold]
            test = new[new.fold == fold]
            threshold = module.select_metric_threshold(val.label, val.probability, objective=OBJECTIVE)
            assert threshold == row.threshold
            assert np.all(test.threshold == threshold)
            # Recreate the original float32 inference dtype exactly.
            actual = module.metrics_at_threshold(test.label, test.probability_full_precision.to_numpy(dtype=np.float32), threshold)
            assert actual == [new_metrics[k][fold - 1] for k in ("Acc", "Pre", "Recall", "F1")]
            assert np.array_equal((test.probability_full_precision >= threshold).astype(int), test.prediction)
            assert not set(zip(val.meta_index, val.drug_index)).intersection(zip(test.meta_index, test.drug_index))
        after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (ORIGINAL / "models" / f"dataset{dataset}").glob("*.py")}
        assert before == after
        report["datasets"].append({"dataset": dataset, "folds": 2,
            "test_scores_exact_match": True, "AUC": new_metrics["Auc"], "AUPR": new_metrics["Prc"],
            "original_sources_unchanged": True})
        print(f"PASS: dataset {dataset}: test logits/scores, AUC/AUPR and best epochs exactly match original", flush=True)
    (ROOT / "refit_verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    static_checks()
    if "--smoke" in sys.argv:
        smoke()


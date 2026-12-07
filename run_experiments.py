"""Run independent GTCC-MDA experiments, aggregate results and draw mean curves.

Defaults: datasets 1/2/3, seeds 42/2024/3407, sequential execution. The cloned
training code retains its own model and training defaults. This launcher never
imports a training module. --dry-run only prints commands and creates nothing.

Every normal invocation starts fresh and overwrites known generated results.
Previous signatures do not block a fresh run. Use --resume explicitly to skip
unchanged completed experiments and retry incomplete ones. Source/data hashes
still validate the new run itself; preprocessed caches retain their own checks.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import uuid


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
OWNER = "GTCC_MDA_Multi_Seed_Val_Accuracy_Refit"
STATE_VERSION = 1
REQUIRED_INPUTS = (
    "association_matrix.csv", "Drug_Fingerprint_sim.csv", "Metabolite_Fingerprint_sim.csv",
    "Drug_mol2vec.csv", "Metabolite_mol2vec.csv",
)
REQUIRED_OUTPUTS = (
    "metrics.csv", "recalls_1.csv", "precisions_1.csv", "fprs_1.csv", "tprs_1.csv",
    "fusion_weights.csv", "fusion_weight_history.csv", "branch_contributions.csv",
    "fusion_weights.png", "fusion_weights.pdf", "test_auc.pdf", "test_prc.pdf",
    "experiment_config.json",
    "classification_thresholds.csv", "validation_predictions.csv",
)
ROUTING_OPTIONS = ("--seed", "--dataset", "--dataset_dir", "--result_dir", "--preprocess_dir", "--k_folds")
RETRY_STATES = {"failed", "interrupted", "incomplete", "running", "validating"}
_AGGREGATION = None


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def json_read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_inside(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f"Expected a path strictly inside {root}: {path}")
    return path


def protect_original_directories(path):
    resolved = Path(path).expanduser().resolve()
    protected = [WORKSPACE / f"GTCC_MDA_dataset{number}" for number in (1, 2, 3)]
    protected += [WORKSPACE / f"Dataset{number}" for number in (1, 2, 3)]
    protected += [HERE / "models"]
    if resolved == WORKSPACE.resolve() or any(resolved == root.resolve() or resolved.is_relative_to(root.resolve()) for root in protected):
        raise ValueError(f"Results and caches must stay outside model source directories: {resolved}")
    return resolved


def pid_alive(pid):
    """Read process liveness only; never signal or stop a foreign process."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            # Access denied is treated as alive; do not overwrite its directory.
            return ctypes.get_last_error() != 87
        try:
            code = wintypes.DWORD()
            return not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class ResultsLock:
    """An OS lock covering both training and aggregate-only operations."""
    def __init__(self, root):
        self.root, self.handle, self.token = Path(root), None, uuid.uuid4().hex

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / ".runner.lock"
        self.handle = path.open("a+b")
        self.handle.seek(0, os.SEEK_END)
        if self.handle.tell() == 0:
            self.handle.write(b"\0")
            self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.handle.close()
            self.handle = None
            raise RuntimeError(f"Another experiment runner is using {self.root}; no jobs were started") from error
        json_write(self.root / "runner_lock.json", {"owner": OWNER, "pid": os.getpid(),
            "token": self.token, "status": "locked", "started": now()})
        return self

    def __exit__(self, *_):
        try:
            json_write(self.root / "runner_lock.json", {"owner": OWNER, "pid": os.getpid(),
                "token": self.token, "status": "released", "updated": now()})
        finally:
            if self.handle is not None:
                self.handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
                self.handle.close()


def aggregation_module():
    global _AGGREGATION
    if _AGGREGATION is None:
        path = HERE / "result_aggregation.py"
        if not path.is_file():
            raise FileNotFoundError(f"Missing aggregation module: {path}")
        spec = importlib.util.spec_from_file_location("gtcc_multi_seed_aggregation", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _AGGREGATION = module
    return _AGGREGATION


def child_environment(seed):
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", PYTHONUTF8="1",
               PYTHONIOENCODING="utf-8", PYTHONHASHSEED=str(seed), MPLBACKEND="Agg")
    return env


def make_job(options, dataset, seed):
    model_dir = HERE / "models" / f"dataset{dataset}"
    dataset_dir = HERE / "dataset" / f"Dataset{dataset}"
    result_parent = options.results_dir / f"dataset{dataset}"
    seed_dir = result_parent / f"seed_{seed}"
    preprocess = options.preprocess_dir / f"dataset{dataset}"
    command = [sys.executable, "-B", "-u", str(model_dir / "train.py"), "--seed", str(seed),
               "--dataset_dir", str(dataset_dir), "--result_dir", str(result_parent),
               "--preprocess_dir", str(preprocess), *options.train_args]
    return {"dataset": dataset, "seed": seed, "model_dir": model_dir, "dataset_dir": dataset_dir,
            "result_parent": result_parent, "seed_dir": seed_dir,
            "summary_path": result_parent / f"seed_{seed}.txt", "preprocess_dir": preprocess,
            "state_path": seed_dir / "runner_state.json", "command": command}


def signature_for(job, options):
    for name in ("train.py", "model.py", "layers.py", "metric.py", "utils.py"):
        if not (job["model_dir"] / name).is_file():
            raise FileNotFoundError(f"Missing cloned model file: {job['model_dir'] / name}")
    for name in REQUIRED_INPUTS:
        if not (job["dataset_dir"] / name).is_file():
            raise FileNotFoundError(f"Missing dataset input: {job['dataset_dir'] / name}")
    sources = {str(path.resolve()): file_hash(path)
               for path in sorted(job["model_dir"].rglob("*.py"))
               if "__pycache__" not in path.parts}
    inputs = {str(path.resolve()): file_hash(path) for path in sorted(job["dataset_dir"].glob("*.csv"))}
    packages = {}
    for package in ("torch", "torch-geometric", "numpy", "scipy", "scikit-learn", "pandas", "matplotlib"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    payload = {"dataset": job["dataset"], "seed": job["seed"], "source_sha256": sources,
               "input_sha256": inputs, "train_args": options.train_args,
               "result_parent": str(job["result_parent"]), "preprocess_dir": str(job["preprocess_dir"]),
               "python_executable": str(Path(sys.executable).resolve()), "python_version": sys.version,
               "package_versions": packages, "child_hash_seed": str(job["seed"]),
               "runtime_environment": {name: os.environ.get(name) for name in
                    ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUBLAS_WORKSPACE_CONFIG")}}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"sha256": hashlib.sha256(encoded).hexdigest(), "payload": payload}


def artifact_paths(job):
    return [job["seed_dir"] / name for name in REQUIRED_OUTPUTS] + [job["summary_path"]]


def fingerprint_artifacts(job, result_root):
    output = {}
    for path in artifact_paths(job):
        assert_inside(path, result_root)
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty completed-run artifact: {path}")
        output[path.resolve().relative_to(result_root.resolve()).as_posix()] = {
            "size_bytes": path.stat().st_size, "sha256": file_hash(path)}
    return output


def matching_completed(job, state, result_root):
    if state.get("status") != "completed" or state.get("return_code") != 0:
        return False
    try:
        return fingerprint_artifacts(job, result_root) == state.get("artifacts")
    except (OSError, ValueError):
        return False


def classify_job(job, options):
    state = None
    error = None
    if job["state_path"].exists():
        try:
            state = json_read(job["state_path"])
        except (OSError, ValueError) as exception:
            error = f"Unreadable previous runner state: {exception}"
    owned = isinstance(state, dict) and state.get("owner") == OWNER and state.get("schema_version") == STATE_VERSION
    if owned and state.get("status") in RETRY_STATES and pid_alive(state.get("child_pid")):
        raise RuntimeError(f"A previous training child may still be running (PID {state['child_pid']}) for {job['seed_dir']}; wait for it to exit before retrying")
    existing = (job["seed_dir"].exists() and any(job["seed_dir"].iterdir())) or job["summary_path"].exists()
    if not options.resume:
        return {"action": "overwrite" if existing else "run", "previous_state": state,
                "reason": "fresh run overwrites previous generated outputs"}
    if not existing:
        return {"action": "run", "previous_state": state, "reason": "new experiment"}
    if not owned:
        raise RuntimeError(f"{job['seed_dir']} contains unfamiliar outputs. {error or ''} Run without --resume to overwrite generated results")
    if state.get("signature_sha256") != job["signature"]["sha256"]:
        raise RuntimeError(f"Source, data, runtime, or training arguments changed for dataset {job['dataset']}, seed {job['seed']}. Run without --resume to start fresh and overwrite generated results")
    if matching_completed(job, state, options.results_dir):
        return {"action": "skip", "previous_state": state, "reason": "matching signature and verified complete artifacts"}
    if state.get("status") in RETRY_STATES or state.get("status") == "completed":
        return {"action": "retry", "previous_state": state, "reason": "same-signature incomplete/failed/interrupted attempt"}
    raise RuntimeError(f"Unknown previous run status for {job['seed_dir']}; run without --resume to overwrite generated results")


def generated_seed_files(job):
    return artifact_paths(job) + [job["seed_dir"] / "console.log", job["state_path"]]


def generated_aggregate_files(options):
    root = options.results_dir
    files = [(root / name, root) for name in (
        "all_results.txt", "aggregation_metadata.json", "fold_metrics.csv", "seed_metrics.csv",
        "dataset_metrics.csv", "plot_metrics_long.csv", "mean_curves_plot.log")]
    for dataset in (1, 2, 3):
        files += [(root / f"dataset{dataset}" / name, root)
                  for name in ("three_seed_summary.txt", "multi_seed_summary.txt", "mean_metrics.csv")]
        files += [(root / "mean_curves" / f"dataset{dataset}_mean_{kind}.csv", root)
                  for kind in ("roc", "pr")]
        files += [(root / "mean_curves" / f"dataset{dataset}_mean_roc_pr.{extension}", root)
                  for extension in ("png", "pdf", "svg")]
    files += [(root / "mean_curves" / name, root) for name in (
        "mean_roc_curves.csv", "mean_pr_curves.csv", "README.txt", "mean_curves_manifest.json")]
    curve_roots = [root / "plot_data"]
    if options.plot_data_dir is not None:
        curve_roots.append(options.plot_data_dir)
    for directory in curve_roots:
        files += [(directory / f"dataset{dataset}_{kind}.csv", directory)
                  for dataset in (1, 2, 3) for kind in ("roc", "pr")]
    return files


def validate_generated_files(files):
    """Validate every named generated file before any overwrite cleanup."""
    targets = []
    seen = set()
    for path, root in files:
        root = Path(root).resolve()
        for candidate in (Path(path), Path(path).with_name(Path(path).name + ".tmp")):
            resolved = assert_inside(candidate, root)
            for part in (candidate, *candidate.parents):
                if part == root:
                    break
                if part.is_symlink() or getattr(part, "is_junction", lambda: False)():
                    raise ValueError(f"Generated output paths cannot use links or junctions: {part}")
            if resolved.exists() and not resolved.is_file():
                raise ValueError(f"Expected a generated result file, found another path type: {resolved}")
            if resolved not in seen:
                seen.add(resolved)
                targets.append(resolved)
    return targets


def overwrite_previous_outputs(jobs, decisions, options):
    """Clear known files only; keep directories, caches and unrelated files."""
    files = generated_aggregate_files(options)
    for job, decision in zip(jobs, decisions):
        if decision["action"] != "skip":
            files.extend((path, options.results_dir) for path in generated_seed_files(job))
    targets = validate_generated_files(files)
    removed = []
    for path in targets:
        if path.exists():
            path.unlink()
            removed.append(str(path))
    print(f"Fresh outputs: cleared {len(removed)} previously generated files; results will be written to {options.results_dir}", flush=True)
    return {"policy": "overwrite", "removed_file_count": len(removed)}


def save_batch_status(options, batch, status, **extra):
    batch.update(status=status, updated=now(), **extra)
    json_write(options.results_dir / "batch_status.json", batch)


def stop_own_child(child):
    if child is None:
        return None
    if child.poll() is None:
        child.terminate()
    try:
        return child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        child.kill()
        return child.wait(timeout=30)


def stream_child(child, logfile):
    messages = queue.Queue()
    def reader():
        try:
            for line in child.stdout:
                messages.put(line)
        except Exception as error:
            messages.put(error)
        finally:
            messages.put(None)
    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    while True:
        try:
            item = messages.get(timeout=0.2)
        except queue.Empty:
            if child.poll() is not None and not thread.is_alive():
                break
            continue
        if item is None:
            break
        if isinstance(item, Exception):
            raise RuntimeError(f"Could not read the training output: {item}")
        logfile.write(item)
        logfile.flush()
        print(item, end="", flush=True)
    thread.join(timeout=5)
    return child.wait()


def print_seed_summary(job, result):
    print(f"\n{'=' * 72}\nDataset {job['dataset']} | seed {job['seed']} | complete five-fold results\n{'=' * 72}")
    text = result.get("summary_text")
    print(text if isinstance(text, str) else job["summary_path"].read_text(encoding="utf-8-sig"), flush=True)


def run_job(job, options, decision):
    fresh = signature_for(job, options)
    if fresh["sha256"] != job["signature"]["sha256"]:
        raise RuntimeError("Source/data changed after preflight; this experiment was not started")
    job["seed_dir"].mkdir(parents=True, exist_ok=True)
    previous = decision.get("previous_state")
    previous = previous if isinstance(previous, dict) else {}
    old_attempt = previous.get("attempt", 0)
    old_attempt = old_attempt if isinstance(old_attempt, int) and old_attempt >= 0 else 0
    state = {"owner": OWNER, "schema_version": STATE_VERSION, "status": "running",
             "dataset": job["dataset"], "seed": job["seed"], "runner_pid": os.getpid(),
             "attempt": old_attempt + 1, "started": now(),
             "command": job["command"], "signature_sha256": fresh["sha256"],
             "signature": fresh["payload"], "output_policy": "resume" if options.resume else "overwrite",
             "return_code": None, "elapsed_seconds": None}
    json_write(job["state_path"], state)
    child = None
    started = time.perf_counter()
    print(f"\nStarting dataset {job['dataset']}, seed {job['seed']}\n{subprocess.list2cmdline(job['command'])}", flush=True)
    try:
        with (job["seed_dir"] / "console.log").open("w", encoding="utf-8") as logfile:
            logfile.write(subprocess.list2cmdline(job["command"]) + "\n")
            logfile.flush()
            flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
            child = subprocess.Popen(job["command"], cwd=str(job["model_dir"]), env=child_environment(job["seed"]),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                bufsize=1, creationflags=flags)
            state["child_pid"] = child.pid
            json_write(job["state_path"], state)
            code = stream_child(child, logfile)
        state["return_code"] = code
        if code != 0:
            raise RuntimeError(f"Training exited with return code {code}; see {job['seed_dir'] / 'console.log'}")
        after = signature_for(job, options)
        if after["sha256"] != fresh["sha256"]:
            raise RuntimeError("Source/data changed during training; this output is not eligible for aggregation")
        state.update(status="validating", updated=now(), elapsed_seconds=time.perf_counter() - started)
        json_write(job["state_path"], state)
        result = aggregation_module().load_seed_result(options.results_dir, job["dataset"], job["seed"])
        state.update(status="completed", finished=now(), elapsed_seconds=time.perf_counter() - started,
                     artifacts=fingerprint_artifacts(job, options.results_dir))
        json_write(job["state_path"], state)
        print_seed_summary(job, result)
        return True
    except KeyboardInterrupt:
        code = stop_own_child(child)
        state.update(status="interrupted", finished=now(), elapsed_seconds=time.perf_counter() - started,
                     return_code=code, error="Interrupted by the user; use --resume to retry this seed and skip completed seeds")
        json_write(job["state_path"], state)
        raise
    except Exception as error:
        code = stop_own_child(child)
        if state["return_code"] is None:
            state["return_code"] = code
        state.update(status="failed", finished=now(), elapsed_seconds=time.perf_counter() - started, error=str(error))
        json_write(job["state_path"], state)
        print(f"FAILED dataset {job['dataset']}, seed {job['seed']}: {error}", file=sys.stderr, flush=True)
        return False
    finally:
        if child is not None and child.stdout is not None:
            child.stdout.close()


def require_completed(job, options):
    state = json_read(job["state_path"])
    if state.get("owner") != OWNER or state.get("schema_version") != STATE_VERSION:
        raise ValueError(f"Missing valid launcher completion marker: {job['state_path']}")
    current = signature_for(job, options)
    if state.get("signature_sha256") != current["sha256"]:
        raise ValueError(f"Completed experiment signature no longer matches: dataset {job['dataset']}, seed {job['seed']}")
    if not matching_completed(job, state, options.results_dir):
        raise ValueError(f"Experiment is not a verified complete run: dataset {job['dataset']}, seed {job['seed']}")


def aggregate_all(jobs, options):
    for job in jobs:
        require_completed(job, options)
    kwargs = {"grid_points": options.grid_points}
    if options.plot_data_dir is not None:
        kwargs["plot_data_dir"] = options.plot_data_dir
    report = aggregation_module().aggregate_results(options.results_dir, options.datasets, options.seeds, **kwargs)
    path = Path(report["all_results_path"])
    print(f"\n{'=' * 72}\nAll requested datasets and seeds completed\n{'=' * 72}")
    print(path.read_text(encoding="utf-8-sig"), flush=True)
    print(f"Saved combined summary: {path}")
    for output in report.get("output_paths", []):
        print(f"Saved: {output}")
    return report


def finish_batch(jobs, options, batch):
    """Keep valid metric results even if the subsequent figure export fails."""
    report = aggregate_all(jobs, options)
    for row in batch["jobs"]:
        row["status"] = "completed"
    save_batch_status(options, batch, "completed", aggregate_valid=True,
                      aggregate_output_paths=report.get("output_paths", []),
                      mean_curve_plot_status="running")
    script = HERE / "plot_mean_roc_pr.py"
    command = [sys.executable, "-B", "-u", str(script),
               "--results-dir", str(options.results_dir),
               "--plot-data-dir", str(report["plot_data_dir"]),
               "--datasets", *map(str, options.datasets)]
    log_path = options.results_dir / "mean_curves_plot.log"
    print("\nGenerating seed-averaged ROC/PR figures and mean-coordinate CSV files...", flush=True)
    try:
        completed = subprocess.run(command, cwd=str(HERE), env=child_environment(0),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        output = completed.stdout or ""
        log_path.write_text(subprocess.list2cmdline(command) + "\n" + output, encoding="utf-8")
        print(output, end="" if output.endswith("\n") else "\n", flush=True)
        if completed.returncode != 0:
            raise RuntimeError(f"Mean-curve plotting exited with code {completed.returncode}; see {log_path}")
        manifest_path = options.results_dir / "mean_curves" / "mean_curves_manifest.json"
        manifest = json_read(manifest_path)
        if (manifest.get("datasets") != options.datasets or manifest.get("seeds") != options.seeds
                or manifest.get("source_metadata_sha256") != file_hash(options.results_dir / "aggregation_metadata.json")):
            raise ValueError("Mean-curve outputs do not match the current completed experiment batch")
        paths = manifest.get("output_files", [])
        if not paths or any(not Path(path).is_file() or Path(path).stat().st_size == 0 for path in paths):
            raise ValueError("The mean-curve export did not produce all figure/data files")
        save_batch_status(options, batch, "completed", aggregate_valid=True,
                          mean_curve_plot_status="completed", mean_curve_output_paths=paths,
                          mean_curve_plot_log=str(log_path), mean_curve_plot_error=None)
        return 0
    except KeyboardInterrupt:
        save_batch_status(options, batch, "completed", aggregate_valid=True,
                          mean_curve_plot_status="interrupted", mean_curve_plot_log=str(log_path))
        print("\nMetric aggregation is complete. Figure export was interrupted; --aggregate-only will regenerate the figures without training.",
              file=sys.stderr, flush=True)
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        save_batch_status(options, batch, "completed", aggregate_valid=True,
                          mean_curve_plot_status="failed", mean_curve_plot_error=str(error),
                          mean_curve_plot_log=str(log_path))
        print(f"Metric aggregation is complete, but automatic mean-curve export failed: {error}\n"
              "Run again with --aggregate-only to retry aggregation and plotting without training.", file=sys.stderr, flush=True)
        return 1


def validate_train_args(values):
    for token in values:
        if token in {"-h", "--help"}:
            raise ValueError("Training help flags are not hyperparameter overrides")
        if not token.startswith("--"):
            continue
        option = token.split("=", 1)[0].replace("-", "_")
        # Reject routed arguments and their argparse abbreviations/aliases.
        if any(name.replace("-", "_").startswith(option) for name in ROUTING_OPTIONS):
            raise ValueError(f"{token} is managed by this launcher and cannot appear in --train-args")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--datasets", type=int, nargs="+", choices=(1, 2, 3), default=[1, 2, 3])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2024, 3407])
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--preprocess-dir", type=Path, default=HERE / "preprocessed")
    parser.add_argument("--plot-data-dir", type=Path, default=None)
    parser.add_argument("--grid-points", type=int, default=1001)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="skip unchanged completed experiments and retry incomplete ones")
    mode.add_argument("--rerun", action="store_true", help="compatibility alias for the default fresh overwrite run")
    parser.add_argument("--dry-run", action="store_true", help="print commands only; create no result directories or files")
    parser.add_argument("--aggregate-only", action="store_true", help="only validate and aggregate unchanged completed experiments")
    parser.add_argument("--train-args", nargs=argparse.REMAINDER, default=[],
                        help="put this option last; forward common training options; routing and five folds stay fixed")
    options = parser.parse_args(argv)
    try:
        if len(set(options.datasets)) != len(options.datasets) or len(set(options.seeds)) != len(options.seeds):
            raise ValueError("Datasets and seeds must not contain duplicates")
        if len(options.seeds) < 2:
            raise ValueError("At least two independent seeds are required for across-seed sample standard deviation")
        if any(seed < 0 or seed > 2**32 - 1 for seed in options.seeds):
            raise ValueError("Seeds must be integers in [0, 2**32-1]")
        if options.grid_points < 2:
            raise ValueError("--grid-points must be at least 2")
        if options.aggregate_only and (options.rerun or options.resume or options.dry_run):
            raise ValueError("--aggregate-only cannot be combined with --resume, --rerun or --dry-run")
        options.results_dir = protect_original_directories(options.results_dir)
        options.preprocess_dir = protect_original_directories(options.preprocess_dir)
        if options.plot_data_dir is not None:
            options.plot_data_dir = protect_original_directories(options.plot_data_dir)
        validate_train_args(options.train_args)
    except ValueError as error:
        parser.error(str(error))
    return options


def main(argv=None):
    options = parse_args(argv)
    jobs = [make_job(options, dataset, seed) for dataset in options.datasets for seed in options.seeds]
    if options.dry_run:
        for index, job in enumerate(jobs, 1):
            print(f"[{index}/{len(jobs)}] Dataset {job['dataset']}, seed {job['seed']}")
            print(subprocess.list2cmdline(job["command"]))
        print("Run policy: " + ("resume matching experiments" if options.resume else "fresh run; overwrite previous generated results"))
        print(f"Dry run only: {len(jobs)} commands; no training, aggregation, or result files were created.")
        return 0
    try:
        with ResultsLock(options.results_dir):
            batch = {"owner": OWNER, "batch_id": uuid.uuid4().hex, "started": now(),
                     "datasets": options.datasets, "seeds": options.seeds, "train_args": options.train_args,
                     "aggregate_only": options.aggregate_only, "resume": options.resume, "aggregate_valid": False,
                     "jobs": [{"dataset": job["dataset"], "seed": job["seed"], "status": "checking"} for job in jobs]}
            save_batch_status(options, batch, "preflight")
            try:
                for job in jobs:
                    job["signature"] = signature_for(job, options)
                if options.aggregate_only:
                    save_batch_status(options, batch, "aggregating")
                    return finish_batch(jobs, options, batch)
                decisions = []
                errors = []
                for job in jobs:
                    try:
                        decisions.append(classify_job(job, options))
                    except (OSError, ValueError, RuntimeError) as error:
                        errors.append(str(error))
                if errors:
                    raise RuntimeError("Preflight failed; no training was started:\n" + "\n".join(errors))
                # Import only the aggregation helper, never cloned model/train modules.
                aggregation_module()
                if any(decision["action"] != "skip" for decision in decisions):
                    cleanup = overwrite_previous_outputs(jobs, decisions, options)
                    save_batch_status(options, batch, "running", previous_output_cleanup=cleanup)
                failed = []
                for index, (job, decision) in enumerate(zip(jobs, decisions)):
                    row = batch["jobs"][index]
                    row.update(action=decision["action"], status="checking" if decision["action"] == "skip" else "running")
                    save_batch_status(options, batch, "running", current_job={"dataset": job["dataset"], "seed": job["seed"]})
                    try:
                        if decision["action"] == "skip":
                            print(f"Skipping dataset {job['dataset']}, seed {job['seed']}: {decision['reason']}", flush=True)
                            require_completed(job, options)
                            result = aggregation_module().load_seed_result(options.results_dir, job["dataset"], job["seed"])
                            print_seed_summary(job, result)
                            row["status"] = "completed"
                        else:
                            row["status"] = "completed" if run_job(job, options, decision) else "failed"
                            if row["status"] == "failed":
                                failed.append((job["dataset"], job["seed"]))
                    except (OSError, ValueError, RuntimeError) as error:
                        row.update(status="failed", error=str(error))
                        failed.append((job["dataset"], job["seed"]))
                        print(f"FAILED dataset {job['dataset']}, seed {job['seed']}: {error}", file=sys.stderr, flush=True)
                    save_batch_status(options, batch, "running")
                if failed:
                    save_batch_status(options, batch, "failed", aggregate_valid=False, failed_jobs=failed)
                    print(f"Incomplete experiments: {failed}. No current across-seed summary is valid; use --resume to retry unchanged failed jobs, or run normally to restart all selected experiments.", file=sys.stderr)
                    return 1
                save_batch_status(options, batch, "aggregating")
                return finish_batch(jobs, options, batch)
            except KeyboardInterrupt:
                for row in batch["jobs"]:
                    if row["status"] == "running":
                        row["status"] = "interrupted"
                save_batch_status(options, batch, "interrupted", aggregate_valid=False)
                raise
            except Exception as error:
                save_batch_status(options, batch, "failed", aggregate_valid=False, error=str(error),
                                  aggregate_note="Any remaining older aggregate files are not validated for this requested batch.")
                raise
    except KeyboardInterrupt:
        print("\nStopped by the user. Use --resume to keep completed seeds, or run normally to restart and overwrite all selected experiments.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import division, print_function

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn import metrics

try:
    from .model import *
    from .metric import *
    from .threshold_metrics import select_metric_threshold, metrics_at_threshold
except ImportError:
    from model import *
    from metric import *
    from threshold_metrics import select_metric_threshold, metrics_at_threshold


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROJECT_ROOT = Path(__file__).resolve().parents[3]

parser = argparse.ArgumentParser()

# Training parameters.
parser.add_argument("--seed", type=int, default=3407)
parser.add_argument("--epochs", type=int, default=1000)
parser.add_argument(
    "--lr", type=float, default=None,
    help="optional alias that overrides peak_lr when explicitly set")
parser.add_argument("--weight_decay", type=float, default=5e-4) # 5e-4
parser.add_argument("--dropout", type=float, default=0.2)
parser.add_argument("--attention_dropout", type=float, default=0.2)
parser.add_argument("--tot_updates", type=int, default=None)
parser.add_argument("--warmup_updates", type=int, default=None)
parser.add_argument("--warmup_ratio", type=float, default=0.05)
parser.add_argument("--peak_lr", type=float, default=0.001)
parser.add_argument("--end_lr", type=float, default=0.0001)
parser.add_argument("--lr_power", type=float, default=1.0)
parser.add_argument("--min_delta", type=float, default=1e-4)
parser.add_argument("--metric_threshold_steps", type=int, default=1000)

# Model parameters.
parser.add_argument("--pe_dim", type=int, default=15)
parser.add_argument("--hops", type=int, default=1)
parser.add_argument("--graphformer_layers", type=int, default=1)
parser.add_argument("--n_heads", type=int, default=8)
parser.add_argument("--node_input", type=int, default=64)
parser.add_argument("--node_hidden", type=int, default=128)
parser.add_argument("--node_output", type=int, default=64)
parser.add_argument("--ffn_dim", type=int, default=256)
parser.add_argument("--GCNII_layers", type=int, default=20)
parser.add_argument("--gcn_hidden", type=int, default=64)
parser.add_argument("--gcnii_alpha", type=float, default=0.1)
parser.add_argument("--gcnii_theta", type=float, default=1.0)
parser.add_argument("--contrast_weight", type=float, default=0.5)
parser.add_argument("--contrast_temperature", type=float, default=0.2)
parser.add_argument("--contrast_balance", type=float, default=0.5)
parser.add_argument("--contrast_dim", type=int, default=64)
parser.add_argument(
    "--aux_weight", type=float, default=0.7,
    help="total weight of local/global auxiliary BCE losses")  #0.7
parser.add_argument("--decoder_hidden", type=int, default=128)
parser.add_argument("--k_folds", type=int, default=5)
parser.add_argument(
    "--inner_val_ratio", type=float, default=0.2,
    help="fraction of each outer-training set reserved for epoch selection",
)
parser.add_argument(
    "--dataset_dir", type=Path, default=PROJECT_ROOT / "GTCC_MDA_Multi_Seed" / "dataset" / "Dataset1")
parser.add_argument(
    "--result_dir",
    type=Path,
    default=Path(__file__).resolve().parent / "results",
    help="parent result directory; each seed gets a seed_<seed> subdirectory and summary text file",
)
parser.add_argument(
    "--preprocess_dir", type=Path,
    default=Path(__file__).resolve().parent / "preprocessed",
    help="root for cached networks, separated by split seed and fold",
) # 新增预处理缓存与 SNF 参数。

parser.add_argument("--snf_k", type=int, default=20)
parser.add_argument("--snf_iterations", type=int, default=10)
parser.add_argument("--graph_k", type=int, default=30)

args = parser.parse_args()
if args.lr is not None:
    args.peak_lr = args.lr
if args.tot_updates is None:
    args.tot_updates = args.epochs
if args.warmup_updates is None:
    args.warmup_updates = int(args.tot_updates * args.warmup_ratio)

if args.epochs <= 0 or args.tot_updates <= 0:
    parser.error("epochs and tot_updates must be positive")
if not 0 <= args.warmup_ratio < 1:
    parser.error("warmup_ratio must be in [0, 1)")
if not 0 <= args.warmup_updates < args.tot_updates:
    parser.error(
        "warmup_updates must satisfy 0 <= warmup_updates < tot_updates")
if args.node_input <= 0 or args.gcn_hidden <= 0:
    parser.error("node_input and gcn_hidden must be positive")
if args.node_output <= 0 or args.ffn_dim <= 0:
    parser.error("node_output and ffn_dim must be positive")
if args.decoder_hidden <= 0 or args.contrast_dim <= 0:
    parser.error("decoder_hidden and contrast_dim must be positive")
if (args.node_hidden <= 0 or args.n_heads <= 0
        or args.node_hidden % args.n_heads != 0):
    parser.error("node_hidden must be positive and divisible by n_heads")
if not 0 <= args.dropout < 1 or not 0 <= args.attention_dropout < 1:
    parser.error("dropout values must be in [0, 1)")
if not 0 <= args.aux_weight <= 1:
    parser.error("aux_weight must be in [0, 1]")
if not 0 <= args.contrast_weight <= 1:
    parser.error("contrast_weight must be in [0, 1]")
if (args.contrast_temperature <= 0
        or not 0 <= args.contrast_balance <= 1):
    parser.error(
        "contrast_temperature must be positive and "
        "contrast_balance in [0, 1]")
if not 0 < args.gcnii_alpha <= 1 or args.gcnii_theta <= 0:
    parser.error(
        "gcnii_alpha must be in (0, 1] and gcnii_theta positive")
if args.pe_dim < 0 or args.hops < 0:
    parser.error("pe_dim and hops must be non-negative")
if args.GCNII_layers < 0 or args.graphformer_layers <= 0:
    parser.error(
        "GCNII_layers must be non-negative and graphformer_layers positive")
if args.k_folds < 2:
    parser.error("k_folds must be at least 2")
if not 0 < args.inner_val_ratio < 1:
    parser.error("inner_val_ratio must be in (0, 1)")
if args.peak_lr <= 0 or args.end_lr < 0 or args.end_lr > args.peak_lr:
    parser.error("learning rates must satisfy 0 <= end_lr <= peak_lr")
if args.lr_power <= 0 or args.min_delta < 0:
    parser.error("lr_power must be positive and min_delta non-negative")
if args.metric_threshold_steps < 2:
    parser.error("metric_threshold_steps must be at least 2")

def prepare_seed_output_paths(parameters):
    """Keep each seed's artifacts separate and record its actual configuration."""
    result_root = parameters.result_dir.expanduser().resolve()
    result_dir = result_root / f"seed_{parameters.seed}"
    result_dir.mkdir(parents=True, exist_ok=True)
    summary_path = result_root / f"seed_{parameters.seed}.txt"
    configuration = {
        "seed": parameters.seed,
        "dataset_dir": str(parameters.dataset_dir.resolve()),
        "result_root": str(result_root),
        "result_dir": str(result_dir),
        "seed_summary_file": str(summary_path),
        "parameters": vars(parameters),
        "evaluation_protocol": {
            "model_selection": "original_inner_validation_AUPR_then_AUC",
            "model_refit": True,
            "threshold_selection": "best_inner_model_validation_Accuracy",
            "threshold_transfer": "frozen_inner_threshold_applied_to_refitted_model",
            "threshold_candidates": "original_unique_score_rank_grid",
            "threshold_ties": "smallest_candidate",
            "positive_rule": "score >= threshold",
            "test_threshold_optimization": False,
        },
    }
    (result_dir / "experiment_config.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    return result_root, result_dir, summary_path


def build_seed_summary(seed, dataset_dir, args_text, best_epochs,
                       validation_auc, validation_aupr, test_metrics_text):
    """Format the final five-fold validation and test results for one seed."""
    lines = [
        f"seed={seed}",
        f"dataset_dir={dataset_dir}",
        f"args {args_text}",
        "Protocol: original full outer-training refit retained; threshold selected on best inner-model validation predictions.",
        "Frozen validation threshold transferred to refitted model; see classification_thresholds.csv and validation_predictions.csv.",
        "## Inner-validation model selection (not outer-test performance)",
    ]
    for fold, (epoch, auc, aupr) in enumerate(
            zip(best_epochs, validation_auc, validation_aupr), start=1):
        lines.append(
            "Fold %d: Best epoch %d, Inner Val AUC: %.4f, Inner Val PRC: %.4f"
            % (fold, epoch, auc, aupr))
    lines.extend([
        f"Best epoch {best_epochs}",
        f"Inner Val AUC {[round(value, 4) for value in validation_auc]}",
        f"Inner Val PRC {[round(value, 4) for value in validation_aupr]}",
        "Best epoch mean: %.4f, standard deviation: %.4f"
        % (np.mean(best_epochs), np.std(best_epochs)),
        "Inner Val AUC mean: %.4f, standard deviation: %.4f"
        % (np.mean(validation_auc), np.std(validation_auc)),
        "Inner Val PRC mean: %.4f, standard deviation: %.4f"
        % (np.mean(validation_aupr), np.std(validation_aupr)),
        "## Outer-test performance (final reporting only)",
        test_metrics_text.rstrip(),
    ])
    return "\n".join(lines) + "\n"


RESULT_ROOT, RESULT_DIR, SEED_SUMMARY_PATH = prepare_seed_output_paths(args)
print(f"Seed {args.seed}: results directory = {RESULT_DIR}")
print(f"Seed {args.seed}: final summary file = {SEED_SUMMARY_PATH}")


def set_global_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def optional_loss_value(loss):
    return float("nan") if loss is None else loss.item()


def build_fold_inputs(association_matrix, cache_dir, feature, num_meta):
    """Construct all graph inputs from the associations available at this stage."""
    Meta_adj, Drug_adj = prepare_fold_similarity_networks(
        association_matrix,
        Drug_fingerprint,
        Meta_fingerprint,
        Drug_labels,
        Meta_labels,
        cache_dir,
        snf_k=args.snf_k,
        snf_iterations=args.snf_iterations,
        graph_k=args.graph_k,
    )

    processed_features = None
    if MODEL_USES_GLOBAL:
        association_graph = constructNet(torch.tensor(association_matrix)).to(device)
        lpe = laplacian_positional_encoding(
            association_graph, args.pe_dim).to(device)
        global_features = torch.cat((feature, lpe), dim=1)
        processed_features = re_features(
            association_graph, global_features, args.hops).to(device)
        model_input_dim = global_features.shape[1]
    else:
        model_input_dim = args.node_input + args.pe_dim

    meta_data = None
    drug_data = None
    if MODEL_USES_LOCAL:
        meta_network = torch.nonzero(Meta_adj, as_tuple=False).t().contiguous()
        meta_data = Data(
            x=feature[:num_meta],
            edge_index=meta_network,
            edge_weight=Meta_adj[meta_network[0], meta_network[1]].to(
                dtype=feature.dtype),
        )
        drug_network = torch.nonzero(Drug_adj, as_tuple=False).t().contiguous()
        drug_data = Data(
            x=feature[num_meta:],
            edge_index=drug_network,
            edge_weight=Drug_adj[drug_network[0], drug_network[1]].to(
                dtype=feature.dtype),
        )

    positive_mask = None
    candidate_mask = None
    if MODEL_USES_CONTRAST:
        meta_positive = Meta_adj.bool() | Meta_adj.bool().t()
        drug_positive = Drug_adj.bool() | Drug_adj.bool().t()
        positive_mask = torch.block_diag(meta_positive, drug_positive).to(device)
        positive_mask.fill_diagonal_(True)
        candidate_mask = torch.block_diag(
            torch.ones_like(meta_positive, dtype=torch.bool),
            torch.ones_like(drug_positive, dtype=torch.bool),
        ).to(device)
    return (
        processed_features, meta_data, drug_data, positive_mask,
        candidate_mask, model_input_dim,
    )


def build_model(model_input_dim, num_meta, num_drug):
    return TransformerModel(
        hops=args.hops,
        output_dim=args.node_output,
        node_feature_dim=args.node_input,
        input_dim=model_input_dim,
        pe_dim=args.pe_dim,
        num_drug=num_drug,
        num_meta=num_meta,
        graphformer_layers=args.graphformer_layers,
        num_heads=args.n_heads,
        hidden_dim=args.node_hidden,
        ffn_dim=args.ffn_dim,
        dropout_rate=args.dropout,
        attention_dropout_rate=args.attention_dropout,
        GCNII_layers=args.GCNII_layers,
        gcn_hidden_dim=args.gcn_hidden,
        gcnii_alpha=args.gcnii_alpha,
        gcnii_theta=args.gcnii_theta,
        contrast_dim=args.contrast_dim,
        contrast_temperature=args.contrast_temperature,
        contrast_balance=args.contrast_balance,
        decoder_hidden_dim=args.decoder_hidden,
    ).to(device)


def run_training_step(
        model, optimizer, scheduler, inputs, positive_edge_index,
        negative_edge_pool, generator):
    """Run one unchanged model-optimization step on a supplied training graph."""
    processed_features, meta_data, drug_data, positive_mask, candidate_mask = inputs
    model.train()
    optimizer.zero_grad()
    sampled_negative_indices = torch.randperm(
        negative_edge_pool.size(1), generator=generator, device=device,
    )[:positive_edge_index.size(1)]
    negative_edge_index = negative_edge_pool[:, sampled_negative_indices]
    edge_index = torch.cat([positive_edge_index, negative_edge_index], dim=1)
    labels = get_link_labels(positive_edge_index, negative_edge_index).to(device)
    details = model(
        processed_features, meta_data, drug_data,
        pair_edge_index=edge_index, positive_mask=positive_mask,
        candidate_mask=candidate_mask, return_details=True,
    )
    criterion = F.binary_cross_entropy_with_logits
    loss_fused = criterion(details["fused_logits"], labels)
    loss_local = (
        None if details["local_logits"] is None
        else criterion(details["local_logits"], labels)
    )
    loss_global = (
        None if details["global_logits"] is None
        else criterion(details["global_logits"], labels)
    )
    if MODEL_USES_LOCAL and MODEL_USES_GLOBAL:
        classification_loss = (
            (1.0 - args.aux_weight) * loss_fused
            + 0.5 * args.aux_weight * (loss_local + loss_global)
        )
    else:
        classification_loss = loss_fused
    contrastive_loss = details["contrastive_loss"]
    loss = (
        (1.0 - args.contrast_weight) * classification_loss
        + args.contrast_weight * contrastive_loss
        if MODEL_USES_CONTRAST else classification_loss
    )
    loss.backward()
    optimizer.step()
    scheduler.step()
    return details, labels, loss, loss_fused, loss_local, loss_global, contrastive_loss


def save_weight_plot(weight_frame, output_dir):
    means = weight_frame[["local_weight", "global_weight"]].mean()
    stds = weight_frame[["local_weight", "global_weight"]].std(ddof=0)
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.bar(
        ["Local (GCNII)", "Global (Graphormer)"],
        means.values,
        yerr=stds.values,
        capsize=5,
        color=["#4C78A8", "#F58518"],
    )
    axis.set_ylim(0, 1)
    axis.set_ylabel("Softmax fusion weight")
    axis.set_title("Branch fusion weights across folds")
    fig.tight_layout()
    fig.savefig(output_dir / "fusion_weights.png", dpi=300)
    fig.savefig(output_dir / "fusion_weights.pdf", bbox_inches="tight")
    plt.close(fig)


def save_weight_history(history_rows, best_rows, output_dir):
    """Persist per-epoch fusion weights and mark each fold's best epoch.

    The table is rewritten after every completed fold so a long training run
    still leaves a valid partial history if it is interrupted later.
    """
    if not history_rows:
        return
    history_frame = pd.DataFrame(history_rows)
    best_epoch_by_fold = {
        int(row["fold"]): int(row["best_epoch"])
        for row in best_rows
    }
    selected_epoch = history_frame["fold"].map(best_epoch_by_fold)
    history_frame["is_best_epoch"] = (
        history_frame["epoch"].eq(selected_epoch).fillna(False)
    )
    history_frame.to_csv(
        output_dir / "fusion_weight_history.csv",
        index=False,
    )


print("args", args)
print(
    "variant",
    {
        "local": MODEL_USES_LOCAL,
        "global": MODEL_USES_GLOBAL,
        "contrast": MODEL_USES_CONTRAST,
    },
)
set_global_seed(args.seed)

(
    Adj, Drug_fingerprint, Meta_fingerprint, Drug_labels, Meta_labels, feature,
    random_index, k_folds,
) = load_data(
    args.seed,
    args.node_input,
    k_folds=args.k_folds,
    dataset_dir=args.dataset_dir,
)  # 原来 load_data() 直接返回已预生成的 Drug_adj 和 Meta_adj；现在改为返回 Drug_fingerprint 和 Meta_fingerprint。
negative_edge_pool = torch.as_tensor(
    np.vstack(np.where(np.asarray(Adj) < 1)),
    dtype=torch.long,
    device=device,
)
total_validation_negatives = sum(len(fold) for fold in random_index)
if total_validation_negatives > negative_edge_pool.size(1):
    raise ValueError("not enough true negatives for disjoint validation folds")
validation_negative_generator = torch.Generator(device=device)
validation_negative_generator.manual_seed(args.seed + 100_000)
validation_negative_order = torch.randperm(
    negative_edge_pool.size(1),
    generator=validation_negative_generator,
    device=device,
)
fold_validation_negative_indices = []
negative_offset = 0
for fold in random_index:
    next_offset = negative_offset + len(fold)
    fold_validation_negative_indices.append(
        validation_negative_order[negative_offset:next_offset])
    negative_offset = next_offset

auc_result = []
acc_result = []
pre_result = []
recall_result = []
f1_result = []
prc_result = []
fprs = []
tprs = []
precisions = []
recalls = []
fold_weight_rows = []
weight_history_rows = []
contribution_frames = []
threshold_rows = []
validation_prediction_frames = []
inner_best_epochs = []
inner_best_auc_result = []
inner_best_prc_result = []

print("seed=%d, evaluating metabolite-drug links...." % args.seed)
for k in range(k_folds):
    print("------this is %dth cross validation------" % (k + 1))
    outer_train = np.matrix(Adj, copy=True)
    outer_test_pos_edge_index = torch.tensor(
        np.array(random_index[k]).T,
        dtype=torch.long,
        device=device,
    )
    val_negative_indices = fold_validation_negative_indices[k]
    outer_test_neg_edge_index = negative_edge_pool[:, val_negative_indices]
    train_negative_mask = torch.ones(
        negative_edge_pool.size(1), dtype=torch.bool, device=device)
    train_negative_mask[val_negative_indices] = False
    fold_train_negative_pool = negative_edge_pool[:, train_negative_mask]

    # The outer test fold is removed before *any* association-derived input.
    outer_train[tuple(np.array(random_index[k]).T)] = 0
    outer_train_pairs = np.asarray(np.where(outer_train > 0)).T
    inner_size = max(1, int(round(
        outer_train_pairs.shape[0] * args.inner_val_ratio)))
    if inner_size >= outer_train_pairs.shape[0]:
        raise ValueError("inner validation split leaves no positive training edges")
    inner_rng = np.random.default_rng(args.seed + 200_000 + k)
    inner_order = inner_rng.permutation(outer_train_pairs.shape[0])
    inner_val_pairs = outer_train_pairs[inner_order[:inner_size]]
    inner_train = np.matrix(outer_train, copy=True)
    inner_train[tuple(inner_val_pairs.T)] = 0
    inner_train_pos_edge_index = torch.tensor(
        np.asmatrix(np.where(inner_train > 0)),
        dtype=torch.long,
        device=device,
    )
    inner_val_pos_edge_index = torch.tensor(
        inner_val_pairs.T, dtype=torch.long, device=device)
    inner_negative_generator = torch.Generator(device=device)
    inner_negative_generator.manual_seed(args.seed + 300_000 + k)
    inner_val_negative_indices = torch.randperm(
        fold_train_negative_pool.size(1), generator=inner_negative_generator,
        device=device,
    )[:inner_size]
    inner_val_neg_edge_index = fold_train_negative_pool[:, inner_val_negative_indices]
    inner_train_negative_mask = torch.ones(
        fold_train_negative_pool.size(1), dtype=torch.bool, device=device)
    inner_train_negative_mask[inner_val_negative_indices] = False
    inner_train_negative_pool = fold_train_negative_pool[:, inner_train_negative_mask]

    cache_root = args.preprocess_dir / f"split_seed_{args.seed}" / f"fold_{k + 1}"
    inner_built = build_fold_inputs(
        inner_train, cache_root / "inner_train", feature, Adj.shape[0])
    inner_inputs, inner_input_dim = inner_built[:5], inner_built[5]
    model = build_model(inner_input_dim, Adj.shape[0], Adj.shape[1])
    initial_model_state = copy.deepcopy(model.state_dict())
    print("total params:", sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.peak_lr,
        weight_decay=args.weight_decay,
    )
    lr_scheduler = PolynomialDecayLR(
        optimizer,
        warmup_updates=args.warmup_updates,
        tot_updates=args.tot_updates,
        lr=args.peak_lr,
        end_lr=args.end_lr,
        power=args.lr_power,
    )
    best_epoch = 0
    best_validation_scores = None
    best_validation_labels = None
    best_inner_auc = -np.inf
    best_inner_prc = -np.inf
    inner_train_generator = torch.Generator(device=device)
    inner_train_generator.manual_seed(args.seed + k)

    for epoch in range(args.epochs):
        start = time.time()
        (train_details, train_labels, loss_train, loss_fused, loss_local,
         loss_global, loss_contrast) = run_training_step(
             model, optimizer, lr_scheduler, inner_inputs,
             inner_train_pos_edge_index, inner_train_negative_pool,
             inner_train_generator)

        model.eval()  #模型验证
        with torch.no_grad():
            val_edge_index = torch.cat(
                [inner_val_pos_edge_index, inner_val_neg_edge_index], dim=1)
            val_details = model(
                *inner_inputs[:3],
                pair_edge_index=val_edge_index,
                return_details=True,
            )
            val_logits = val_details["fused_logits"]
            train_scores = torch.sigmoid(
                train_details["fused_logits"]).detach().cpu().numpy()
            train_auc = metrics.roc_auc_score(
                train_labels.detach().cpu().numpy(),
                train_scores,
            )

            score_val = torch.sigmoid(
                val_logits).detach().cpu().numpy()
            label_val = get_link_labels(
                inner_val_pos_edge_index, inner_val_neg_edge_index).cpu().numpy()
            metric_tmp = get_metrics_fast(
                label_val,
                score_val,
                threshold_steps=args.metric_threshold_steps,
            )
            fpr, tpr, _ = metrics.roc_curve(label_val, score_val)
            precision, recall, _ = metrics.precision_recall_curve(
                label_val, score_val)
            val_auc = metrics.auc(fpr, tpr)
            val_prc = metrics.auc(recall, precision)
            weights = val_details["fusion_weights"].detach().cpu().numpy()
            weight_history_rows.append({
                "fold": k + 1,
                "epoch": epoch + 1,
                "local_weight": float(weights[0]),
                "global_weight": float(weights[1]),
                "train_loss": float(loss_train.item()),
                "val_auc": float(val_auc),
                "val_aupr": float(val_prc),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            })

            print(
                "Epoch:", epoch + 1,
                "Train Loss: %.4f" % loss_train.item(),
                "Fused BCE: %.4f" % loss_fused.item(),
                "Local BCE: %.4f" % optional_loss_value(loss_local),
                "Global BCE: %.4f" % optional_loss_value(loss_global),
                "Contrast: %.4f" % optional_loss_value(loss_contrast),
                "Weights: [%.4f, %.4f]" % (weights[0], weights[1]),
                "Acc: %.4f" % metric_tmp[0],
                "F1: %.4f" % metric_tmp[3],
                "Train AUC: %.4f" % train_auc,
                "Inner Val AUC: %.4f" % val_auc,
                "Inner Val PRC: %.4f" % val_prc,
                "Time: %.2f" % (time.time() - start),
            )

            prc_improved = val_prc > best_inner_prc + args.min_delta
            prc_tied = abs(val_prc - best_inner_prc) <= args.min_delta
            auc_improved = val_auc > best_inner_auc + args.min_delta
            if prc_improved or (prc_tied and auc_improved):
                best_epoch = epoch + 1
                best_inner_auc = val_auc
                best_inner_prc = val_prc
                # Copy only: no additional model calls or RNG consumption.
                best_validation_scores = score_val.copy()
                best_validation_labels = label_val.copy()

    # Select on the best inner model's held-out validation predictions only.
    # CPU-only deterministic bookkeeping preserves the original RNG streams.
    if best_validation_scores is None:
        raise RuntimeError("No finite inner-validation model was selected")
    selected_threshold = select_metric_threshold(
        best_validation_labels, best_validation_scores,
        objective="Accuracy",
        threshold_steps=args.metric_threshold_steps)
    validation_metrics = metrics_at_threshold(
        best_validation_labels, best_validation_scores,
        selected_threshold, digits=None)
    threshold_rows.append({
        "fold": k + 1, "best_epoch": best_epoch,
        "threshold": selected_threshold, "threshold_source": "inner_validation",
        "selection_metric": "Accuracy", "threshold_steps": args.metric_threshold_steps,
        "tie_break": "smallest_candidate", "positive_rule": "score >= threshold",
        "transferred_to_refitted_model": True,
        "validation_accuracy": validation_metrics[0],
        "validation_precision": validation_metrics[1],
        "validation_recall": validation_metrics[2],
        "validation_f1": validation_metrics[3],
        "validation_auc": best_inner_auc, "validation_aupr": best_inner_prc,
    })
    validation_edges = torch.cat(
        [inner_val_pos_edge_index, inner_val_neg_edge_index], dim=1).cpu().numpy()
    validation_prediction_frames.append(pd.DataFrame({
        "fold": k + 1, "meta_index": validation_edges[0],
        "drug_index": validation_edges[1], "label": best_validation_labels,
        "probability": best_validation_scores.astype(float),
        "threshold": selected_threshold,
        "prediction": (best_validation_scores >= selected_threshold).astype(int),
    }))
    pd.DataFrame(threshold_rows).to_csv(
        RESULT_DIR / "classification_thresholds.csv", index=False)
    pd.concat(validation_prediction_frames, ignore_index=True).to_csv(
        RESULT_DIR / "validation_predictions.csv", index=False)

    # Retrain from the same initialization on all outer-development positives.
    # Keep the inner-validation model-selection result separate from the
    # outer-test metrics.  These values are used for hyperparameter comparison.
    inner_best_epochs.append(best_epoch)
    inner_best_auc_result.append(best_inner_auc)
    inner_best_prc_result.append(best_inner_prc)
    outer_built = build_fold_inputs(
        outer_train, cache_root / "outer_train", feature, Adj.shape[0])
    outer_inputs, outer_input_dim = outer_built[:5], outer_built[5]
    final_model = build_model(outer_input_dim, Adj.shape[0], Adj.shape[1])
    final_model.load_state_dict(initial_model_state)
    final_optimizer = torch.optim.AdamW(
        final_model.parameters(), lr=args.peak_lr,
        weight_decay=args.weight_decay)
    final_scheduler = PolynomialDecayLR(
        final_optimizer, warmup_updates=args.warmup_updates,
        tot_updates=args.tot_updates, lr=args.peak_lr, end_lr=args.end_lr,
        power=args.lr_power)
    final_generator = torch.Generator(device=device)
    final_generator.manual_seed(args.seed + 400_000 + k)
    outer_train_pos_edge_index = torch.tensor(
        np.asmatrix(np.where(outer_train > 0)), dtype=torch.long, device=device)
    for _ in range(best_epoch):  # 从头训练 best_epoch 次
        run_training_step(
            final_model, final_optimizer, final_scheduler, outer_inputs,
            outer_train_pos_edge_index, fold_train_negative_pool,
            final_generator)

    final_model.eval()
    with torch.no_grad():
        outer_test_edge_index = torch.cat(
            [outer_test_pos_edge_index, outer_test_neg_edge_index], dim=1)
        outer_details = final_model(
            *outer_inputs[:3], pair_edge_index=outer_test_edge_index,
            return_details=True)
        outer_logits = outer_details["fused_logits"]
        outer_scores = torch.sigmoid(outer_logits).cpu().numpy()
        outer_labels = get_link_labels(
            outer_test_pos_edge_index, outer_test_neg_edge_index).cpu().numpy()
        outer_metrics = metrics_at_threshold(
            outer_labels, outer_scores, selected_threshold)
        outer_fpr, outer_tpr, _ = metrics.roc_curve(outer_labels, outer_scores)
        outer_precision, outer_recall, _ = metrics.precision_recall_curve(
            outer_labels, outer_scores)
        outer_auc = metrics.auc(outer_fpr, outer_tpr)
        outer_prc = metrics.auc(outer_recall, outer_precision)
        outer_weights = outer_details["fusion_weights"].cpu().numpy()
        local_logits = outer_details["local_logits"]
        global_logits = outer_details["global_logits"]
        if local_logits is None:
            local_logits = torch.zeros_like(outer_logits)
        if global_logits is None:
            global_logits = torch.zeros_like(outer_logits)
        edge_np = outer_test_edge_index.cpu().numpy()
        best_contributions = pd.DataFrame({
            "fold": k + 1, "meta_index": edge_np[0], "drug_index": edge_np[1],
            "label": outer_labels, "local_weight": outer_weights[0],
            "global_weight": outer_weights[1],
            "local_logit": local_logits.cpu().numpy(),
            "global_logit": global_logits.cpu().numpy(),
            "local_contribution": outer_weights[0] * local_logits.cpu().numpy(),
            "global_contribution": outer_weights[1] * global_logits.cpu().numpy(),
            "fused_logit": outer_logits.cpu().numpy(), "probability": outer_scores,
            "probability_full_precision": outer_scores.astype(float),
            "threshold": selected_threshold,
            "prediction": (outer_scores >= selected_threshold).astype(int),
        })

    print("Fold:", k + 1, "Selected inner epoch:", best_epoch,
          "Frozen validation Accuracy threshold: %.10g" % selected_threshold,
          "Outer Test AUC: %.4f" % outer_auc,
          "Outer Test PRC: %.4f" % outer_prc,
          "Weights: [%.4f, %.4f]" % (outer_weights[0], outer_weights[1]))
    acc_result.append(outer_metrics[0])
    pre_result.append(outer_metrics[1])
    recall_result.append(outer_metrics[2])
    f1_result.append(outer_metrics[3])
    auc_result.append(round(outer_auc, 4))
    prc_result.append(round(outer_prc, 4))
    fprs.append(outer_fpr)
    tprs.append(outer_tpr)
    recalls.append(outer_recall)
    precisions.append(outer_precision)
    fold_weight_rows.append({
        "fold": k + 1,
        "best_epoch": best_epoch,
        "local_weight": outer_weights[0],
        "global_weight": outer_weights[1],
    })
    contribution_frames.append(best_contributions)
    save_weight_history(weight_history_rows, fold_weight_rows, RESULT_DIR)

print("## Training Finished !")
print("args", args)
print("## Inner-validation model selection (not outer-test performance)")
for fold, (best_epoch, inner_auc, inner_prc) in enumerate(
        zip(inner_best_epochs, inner_best_auc_result, inner_best_prc_result),
        start=1):
    print(
        "Fold %d: Best epoch %d, Inner Val AUC: %.4f, Inner Val PRC: %.4f"
        % (fold, best_epoch, inner_auc, inner_prc))
print("Best epoch", inner_best_epochs)
print("Inner Val AUC", [round(value, 4) for value in inner_best_auc_result])
print("Inner Val PRC", [round(value, 4) for value in inner_best_prc_result])
print(
    "Best epoch mean: %.4f, standard deviation: %.4f"
    % (np.mean(inner_best_epochs), np.std(inner_best_epochs)))
print(
    "Inner Val AUC mean: %.4f, standard deviation: %.4f"
    % (np.mean(inner_best_auc_result), np.std(inner_best_auc_result)))
print(
    "Inner Val PRC mean: %.4f, standard deviation: %.4f"
    % (np.mean(inner_best_prc_result), np.std(inner_best_prc_result)))
print("## Outer-test performance (final reporting only)")
print("Acc", acc_result)
print("Pre", pre_result)
print("Recall", recall_result)
print("F1", f1_result)
print("Auc", auc_result)
print("Prc", prc_result)
metric_summary = (
    "AUC mean: %.4f, standard deviation: %.4f\n"
    "Accuracy mean: %.4f, standard deviation: %.4f\n"
    "Precision mean: %.4f, standard deviation: %.4f\n"
    "Recall mean: %.4f, standard deviation: %.4f\n"
    "F1-score mean: %.4f, standard deviation: %.4f\n"
    "PRC mean: %.4f, standard deviation: %.4f"
    % (
        np.mean(auc_result), np.std(auc_result),
        np.mean(acc_result), np.std(acc_result),
        np.mean(pre_result), np.std(pre_result),
        np.mean(recall_result), np.std(recall_result),
        np.mean(f1_result), np.std(f1_result),
        np.mean(prc_result), np.std(prc_result),
    )
)
print(metric_summary)

# Preserve the historical result-directory convention: a compact text summary
# with fold-level metric lists followed by mean and standard deviation.
metrics_text = "\n".join([
    f"Acc {acc_result}",
    f"Pre {pre_result}",
    f"Recall {recall_result}",
    f"F1 {f1_result}",
    f"Auc {auc_result}",
    f"Prc {prc_result}",
    metric_summary,
]) + "\n"
(RESULT_DIR / "metrics.csv").write_text(metrics_text, encoding="utf-8")
SEED_SUMMARY_PATH.write_text(
    build_seed_summary(
        args.seed, args.dataset_dir.resolve(), args, inner_best_epochs,
        inner_best_auc_result, inner_best_prc_result, metrics_text),
    encoding="utf-8")
print(f"Saved seed summary: {SEED_SUMMARY_PATH}")

pd.DataFrame(recalls).to_csv(
    RESULT_DIR / "recalls_1.csv", index=False)
pd.DataFrame(precisions).to_csv(
    RESULT_DIR / "precisions_1.csv", index=False)
pd.DataFrame(fprs).to_csv(
    RESULT_DIR / "fprs_1.csv", index=False)
pd.DataFrame(tprs).to_csv(
    RESULT_DIR / "tprs_1.csv", index=False)

weight_frame = pd.DataFrame(fold_weight_rows)
weight_frame.to_csv(RESULT_DIR / "fusion_weights.csv", index=False)
save_weight_history(weight_history_rows, fold_weight_rows, RESULT_DIR)
pd.concat(contribution_frames, ignore_index=True).to_csv(
    RESULT_DIR / "branch_contributions.csv", index=False)
save_weight_plot(weight_frame, RESULT_DIR)

plot_auc_curves(
    fprs, tprs, auc_result, directory=RESULT_DIR, name="test_auc")
plot_prc_curves(
    precisions, recalls, prc_result,
    directory=RESULT_DIR, name="test_prc")

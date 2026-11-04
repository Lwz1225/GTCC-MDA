# GTCC-MDA

**GTCC-MDA: A GNN–graph Transformer collaborative contrastive learning framework for metabolite–drug association prediction**

GTCC-MDA uses two graph views to represent complementary relationships. A local GCNII branch encodes metabolite and drug similarity networks constructed through molecular-fingerprint/GIP fusion and weighted mutual-KNN selection. A global graph Transformer branch encodes Laplacian positional information and multi-hop contexts from the metabolite–drug association graph. Bidirectional multi-positive contrastive learning coordinates the projected representations, while branch-specific decoders and learnable late fusion combine their predictions.

![Overview of the GTCC-MDA framework](assets/gtcc-mda-framework.png)

**Figure 1. Overview of GTCC-MDA for metabolite–drug association prediction.** (A) Data collection, molecular features, and similarity-network construction. (B) Local structural encoding with GCNII. (C) Global association-context encoding with a graph Transformer. (D) Local–global collaborative contrastive learning, branch-specific prediction, and learnable late fusion. [Download the original PDF](assets/gtcc-mda-framework.pdf).

Self-contained code and prepared inputs for GTCC-MDA metabolite–drug association prediction. The default experiment runs five-fold cross-validation on three datasets with random seeds **42, 2024, and 3407**. It saves each run separately, aggregates the seed-level results, and draws mean ROC and precision–recall curves.

## Repository structure

```text
.
├── assets/                  # Framework image and original PDF
├── dataset/
│   ├── dataset1/
│   ├── dataset2/
│   └── dataset3/
├── models/
│   ├── dataset1/
│   ├── dataset2/
│   └── dataset3/
├── preprocessed/
├── results/
├── run_experiments.py
├── result_aggregation.py
├── plot_mean_roc_pr.py
├── run_all.bat
└── requirements.txt
```

Each model directory contains its training entry point, model, layers, metrics, utilities, and the SNF/weighted mutual-KNN implementation. Data and output paths are resolved relative to this repository.

## Environment

The development environment uses Python **3.13.14**. The recorded package versions are listed in `requirements.txt`; its PyTorch version was used with the **2.12.1+cu130** build. Select a PyTorch build compatible with your hardware and environment when setting up GPU execution. The code selects CUDA when available and otherwise uses the CPU.

Install dependencies in an activated Python environment:

```bash
python -m pip install -r requirements.txt
```

Precomputed Mol2vec features are included. The original Excel workbooks and the complete archived `preprocessed` and `results` directories are also retained for inspection. Training uses the prepared CSV inputs and does not require RDKit or a Mol2vec training model.

## Prepared datasets

| Dataset | Source | Metabolites | Drugs | Positive associations |
| --- | --- | ---: | ---: | ---: |
| 1 | DrugBank 6.0 | 415 | 649 | 2,204 |
| 2 | HMDB 5.0 | 428 | 583 | 1,861 |
| 3 | Deduplicated integration of Datasets 1 and 2 | 447 | 673 | 2,333 |

Dataset 3 extends the coverage of the first two datasets; it is not an independent external dataset.

Each `dataset/datasetN` directory contains exactly five runtime inputs:

| File | Input |
| --- | --- |
| `association_matrix.csv` | Binary matrix with metabolite rows and drug columns |
| `Drug_Fingerprint_sim.csv` | Drug molecular-fingerprint similarity matrix |
| `Metabolite_Fingerprint_sim.csv` | Metabolite molecular-fingerprint similarity matrix |
| `Drug_mol2vec.csv` | Prepared 300-dimensional drug features |
| `Metabolite_mol2vec.csv` | Prepared 300-dimensional metabolite features |

Keep the packaged entity order and CSV headers. GIP similarities and the local SNF/mutual-KNN networks are reconstructed from the associations visible at each training stage and cached automatically.

The original workbooks are preserved under their original filenames:

| Dataset directory | Original workbook |
| --- | --- |
| `dataset/dataset1` | `Drug-Metabolite.xlsx` |
| `dataset/dataset2` | `HMDB_Drug-Metabolite.xlsx` |
| `dataset/dataset3` | `Drug-Metabolite.xlsx` |

## Included experiment archives

The complete `preprocessed` directory contains 450 files: 180 NumPy arrays, 180 Excel network exports, and 90 metadata JSON files. They are organized by dataset, seed, fold, and the `inner_train` or `outer_train` stage. These files archive fold-specific graph inputs and cache signatures; they do not constitute complete positive/pseudo-negative pair-list exports. The complete `results` directory contains 185 files, including seed-level outputs, logs, summaries, and plotting inputs. These directories, their logs, and the original workbooks are not excluded by `.gitignore`.

The archives were copied byte-for-byte from the original experiment directory. Historical configurations, source paths, and signatures are retained as recorded, rather than rewritten to describe a new run. Saved tables, figures, and CSV files can be inspected directly. Strict `--resume` and `--aggregate-only` checks may reject these historical signatures after relocating the project or changing its source files. These modes are intended for results generated with the matching checkout and runtime.

## Run experiments

Run commands from the repository root. First inspect the nine-run plan without training or creating output files:

```bash
git clone https://github.com/Lwz1225/GTCC-MDA.git
cd GTCC-MDA
python -B run_experiments.py --dry-run
```

Run all datasets and seeds:

```bash
python -B -u run_experiments.py
```

On Windows, `run_all.bat` uses `python` from the active environment. An optional `GTCC_MDA_PYTHON` environment variable can specify a different interpreter. In an IDE, select the appropriate Python environment and run `run_experiments.py`.

Useful options:

```bash
# Select datasets; the default seeds remain 42, 2024, and 3407.
python -B -u run_experiments.py --datasets 1 3

# Skip completed runs only when source, data, arguments, and runtime signatures match.
python -B -u run_experiments.py --resume

# For matching completed runs: regenerate summaries and mean curves without training.
python -B run_experiments.py --aggregate-only

# Apply a common training override to every selected dataset and seed.
python -B -u run_experiments.py --train-args --epochs 1000
```

Normal execution starts fresh and replaces the selected runs' generated results, including corresponding files in the included result archive. Use `--resume` explicitly to reuse matching completed runs; it restarts incomplete runs rather than restoring an interrupted epoch checkpoint. Results and preprocessing caches are created automatically when needed and are retained in this repository.

## Main model parameters

Training options are forwarded through `--train-args`. These are the packaged defaults; the launcher manages dataset paths, seeds, and the five-fold setting.

| Option | Default |
| --- | ---: |
| `--epochs` | 1000 |
| `--inner_val_ratio` | 0.2 |
| `--peak_lr` / `--end_lr` | 0.001 / 0.0001 |
| `--weight_decay` | 0.0005 |
| `--dropout` / `--attention_dropout` | 0.2 / 0.2 |
| `--node_input` / `--node_hidden` / `--node_output` | 64 / 128 / 64 |
| `--GCNII_layers` / `--gcn_hidden` | 20 / 64 |
| `--gcnii_alpha` / `--gcnii_theta` | 0.1 / 1.0 |
| `--graphformer_layers` / `--n_heads` | 1 / 8 |
| `--hops` / `--pe_dim` | 1 / 15 |
| `--contrast_dim` / `--contrast_temperature` | 64 / 0.2 |
| `--contrast_balance` / `--contrast_weight` | 0.5 / 0.5 |
| `--aux_weight` / `--decoder_hidden` | 0.7 / 128 |

## Included and generated outputs

```text
results/
├── dataset1/
│   ├── seed_42/
│   ├── seed_2024/
│   ├── seed_3407/
│   ├── seed_42.txt
│   ├── seed_2024.txt
│   ├── seed_3407.txt
│   └── mean_metrics.csv
├── dataset2/
├── dataset3/
├── fold_metrics.csv
├── seed_metrics.csv
├── dataset_metrics.csv
├── plot_metrics_long.csv
├── all_results.txt
├── plot_data/
└── mean_curves/
```

Each seed directory contains its metrics, configuration, console log, ROC/PR coordinates, and branch-fusion analyses. Preprocessing caches are stored separately in `preprocessed/datasetN/split_seed_SEED/`.

The default nine runs comprise 45 test-fold evaluations. Within-seed summaries use the mean and population SD of five fold scores (`ddof=0`). Across-seed summaries use the mean and sample SD of the three seed-level five-fold means (`ddof=1`). The 15 folds for a dataset are not treated as 15 independent repetitions.

Validation AUPR, with AUC used for near ties, selects training epochs. Models are refitted on the combined training and validation associations. The preserved classification evaluator selects a threshold maximizing F1 on held-out labels; accuracy, precision, recall, and F1 follow that existing rule. AUC and AUPR are calculated from prediction scores.

The archived ranking results below are the means and sample SDs of the three seed-level five-fold means, expressed as percentages. The underlying values are in `results/dataset_metrics.csv`.

| Dataset | AUC (%) | AUPR (%) |
| --- | ---: | ---: |
| 1 | 96.17 ± 0.18 | 96.27 ± 0.25 |
| 2 | 95.33 ± 0.22 | 95.33 ± 0.26 |
| 3 | 95.97 ± 0.21 | 96.08 ± 0.13 |

Per-seed `metrics.csv` files retain the original text-based format. The root-level `fold_metrics.csv`, `seed_metrics.csv`, and `dataset_metrics.csv` are structured CSV tables for analysis.

After all requested runs complete, mean ROC/PR figures and two-column mean-curve CSV files are generated automatically under `results/mean_curves/`. Curves are averaged across folds within each seed and then across seeds. To redraw them from completed results:

```bash
python -B plot_mean_roc_pr.py
```

`datasetN_mean_roc.csv` contains `FPR,TPR`; `datasetN_mean_pr.csv` contains `Recall,Precision`. Their coordinates are already averaged and do not require another averaging step.

## Citation

If you use this implementation or its datasets, please cite the corresponding GTCC-MDA paper. Complete bibliographic information will be added after publication.

## Contact

Wenzhi Liu — [194202835@xbmu.edu.cn](mailto:194202835@xbmu.edu.cn)

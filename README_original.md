# GTCC-MDA：三个数据集的多随机种子实验

默认依次运行 Dataset 1、2、3，每个数据集分别使用 **42、2024、3407** 三个随机种子，共 9 次完整五折实验。**每次直接运行都会重新执行所选实验，并覆盖对应的同名结果文件**；无需添加 `--rerun`，历史代码或参数与当前配置不同也不会阻止默认重跑。每个种子完成后打印其结果，全部完成后打印各种子指标及三个种子的汇总，并自动生成平均 ROC/PR 曲线图及简化坐标 CSV。

本目录包含从 `GTCC_MDA_dataset1`、`GTCC_MDA_dataset2`、`GTCC_MDA_dataset3` 复制的独立实现。三个原目录保持不变；没有复制或复用它们的已有结果。复制的模型、损失、超参数默认值、数据划分、验证集选择轮数、重训和测试流程均保留。仅调整复制代码中的项目根目录定位，并由总脚本传入种子、数据和独立输出路径。复制来源与文件哈希见 `source_manifest.json`。

## 运行

双击本目录的 **`run_all.bat`**，即可按顺序运行全部 9 次实验，无需修改代码中的随机种子。该文件优先使用本机 `D:\Anaconda\envs\pytorch\python.exe`；若该解释器不存在，则使用环境中的 `python`。

也可以在 PowerShell 中运行：

```powershell
& 'D:\Anaconda\envs\pytorch\python.exe' -B -u 'E:\论文投稿\第六篇\graphormer-NAG-server-data1\GTCC_MDA_Multi_Seed\run_experiments.py'
```

在 IDE 中使用原来的 PyTorch 环境直接运行 `run_experiments.py` 也可以，脚本参数留空即可重新运行全部 9 次实验。无需分别运行 `models` 中的训练文件。覆盖范围限于本运行器生成的已知结果文件，不清理预处理缓存，也不修改三个原模型目录。

只查看运行计划，不执行训练或创建结果文件：

```powershell
& 'D:\Anaconda\envs\pytorch\python.exe' -B '.\GTCC_MDA_Multi_Seed\run_experiments.py' --dry-run
```

如需中断后续跑，显式添加 `--resume`。程序仅在代码、数据、配置和结果签名一致时跳过已完成实验，并重新执行未完成的实验：

```powershell
& 'D:\Anaconda\envs\pytorch\python.exe' -B '.\GTCC_MDA_Multi_Seed\run_experiments.py' --resume
```

重新检查已有完整结果并生成汇总、平均 ROC/PR 曲线图（严格核验已完成实验的配置，不重新训练）：

```powershell
& 'D:\Anaconda\envs\pytorch\python.exe' -B '.\GTCC_MDA_Multi_Seed\run_experiments.py' --aggregate-only
```

以上相对路径命令在项目根目录执行。若需要统一调整训练参数，将 `--train-args` 放在命令最后，例如 `--train-args --epochs 1000`。同一批次的所有数据集和种子会收到相同的参数；种子和数据、结果、缓存路径由总脚本管理，交叉验证固定为五折。

## 输出位置

所有结果默认位于本目录的 `results` 文件夹中：

```text
results/
  dataset1/
    seed_42.txt                    # seed 42 的完整五折摘要
    seed_2024.txt                  # seed 2024 的完整五折摘要
    seed_3407.txt                  # seed 3407 的完整五折摘要
    seed_42/                      # 对应种子的原始结果和运行日志
      metrics.csv
      experiment_config.json
      console.log
      runner_state.json
      fprs_1.csv, tprs_1.csv
      recalls_1.csv, precisions_1.csv
      fusion_weights.csv
      fusion_weight_history.csv
      branch_contributions.csv
      test_auc.pdf, test_prc.pdf
      fusion_weights.png, fusion_weights.pdf
    seed_2024/
    seed_3407/
    three_seed_summary.txt        # 三个种子的逐项结果与汇总
    mean_metrics.csv              # 六项指标的三个种子均值和标准差
  dataset2/                       # 与 dataset1 相同的结构
  dataset3/
  fold_metrics.csv                # 9 次实验共 45 折的指标、验证指标与最佳轮数
  seed_metrics.csv                # 9 行，每个数据集/种子的五折均值与标准差
  dataset_metrics.csv             # 3 行，每个数据集的三个种子汇总
  plot_metrics_long.csv           # 指标长表，含 fold/seed/dataset 三种统计单位
  all_results.txt                 # 三个数据集的全部种子摘要与汇总
  aggregation_metadata.json      # 统计口径、实际配置、文件来源及哈希
  batch_status.json               # 当前批次状态及汇总有效性
  plot_data/
    dataset1_roc.csv, dataset1_pr.csv
    dataset2_roc.csv, dataset2_pr.csv
    dataset3_roc.csv, dataset3_pr.csv
```

`metrics.csv` 沿用原实现：虽然扩展名为 CSV，内容仍为六项指标列表及均值、标准差的文本。后续制表和绘图可直接使用新生成的规范表格 `seed_metrics.csv`、`dataset_metrics.csv`、`plot_metrics_long.csv`。

预处理缓存单独保存在本目录的 `preprocessed/datasetN/split_seed_SEED/`，不会写入原模型目录。

## 汇总与绘图的统计口径

- 每个种子保留其 5 折原始指标，并计算五折均值和标准差；折间标准差沿用原实现的 `ddof=0`。
- 每个数据集的最终结果先取得三个种子各自的五折均值，再计算这三个均值的平均值及样本标准差（`ddof=1`）。不会把 15 折混在一起当作 15 次独立重复实验。
- 指标均保存为 0–1 范围的小数。绘制百分数指标时乘以 100。
- `plot_metrics_long.csv` 的 `level` 列区分 `fold`、`seed`、`dataset`，`sd_ddof` 和 `unit_definition` 列明确标准差及统计单位。绘制三个种子的汇总柱状图时，选择 `level=dataset`。
- ROC/PR 数据先按原实现的插值及端点规则计算每个种子的五折平均曲线，再计算三个种子曲线的平均值和样本标准差。各文件保存横坐标、三个种子的曲线、平均曲线及标准差。上下界为裁剪至 0–1 的均值 ± 1 SD，不是置信区间。
- 曲线图例使用记录的 AUC/AUPR 的平均值及跨种子标准差；平均曲线的积分面积另存于元数据中，不替代指标均值。

## 默认覆盖与显式续跑

- **默认运行：** 按当前代码和参数重新执行全部所选数据集与种子的实验，将新结果写入原来的结果路径。旧的对应种子输出、指标汇总及平均曲线图会清理后重建，不再生成历史归档目录。既有结果的配置不同不会触发原来的签名不符报错。
- **`--resume`：** 核验代码、数据、训练参数、运行环境和结果文件；完整且匹配的实验跳过，配置一致的失败或中断实验重新执行并覆盖对应结果。若签名不一致，程序会提示去掉 `--resume`，按当前配置重新运行。
- **`--rerun`：** 保留为兼容参数，与默认的覆盖重跑行为相同，不必再专门添加。
- **`--aggregate-only`：** 严格核验已完成实验的配置，仅重新生成指标汇总、平均曲线坐标和图片，不执行训练。

这里的重新执行是重新完成该种子的五折实验，不从中断的 epoch 继续训练。中断后再次直接运行，会重新执行全部所选实验；希望跳过已完成实验时，请使用 `--resume`。

任一种子未完整完成时，程序保存日志并以非零状态结束，不使用旧结果补齐当前批次，也不生成不完整的三个种子平均结果。`Ctrl+C` 只停止本脚本当前启动的训练子进程。相同 `results` 目录同时只允许一个总脚本运行。

覆盖和清理仅针对本运行器生成的已知结果文件；三个原模型目录、数据集和 `preprocessed` 缓存不在清理范围内。代码验证不需要启动正式训练，正式实验由你运行总脚本后执行。

## 直接绘制三个种子的平均 ROC/PR 曲线

通过 `run_all.bat` 或 `run_experiments.py` 完成九次实验后，程序会自动调用 `plot_mean_roc_pr.py`，导出简化平均坐标并保存曲线图，无需另外运行绘图脚本。使用 `--aggregate-only` 重新汇总时同样会自动绘图。

如果只想重画已有平均曲线，也可以单独运行绘图脚本，无需重新训练：

```powershell
& 'D:\Anaconda\envs\pytorch\python.exe' -B '.\GTCC_MDA_Multi_Seed\plot_mean_roc_pr.py'
```

输出在 `results/mean_curves/`：

- `dataset1_mean_roc.csv`、`dataset2_mean_roc.csv`、`dataset3_mean_roc.csv`：仅含 `FPR,TPR` 两列。
- `dataset1_mean_pr.csv`、`dataset2_mean_pr.csv`、`dataset3_mean_pr.csv`：仅含 `Recall,Precision` 两列。
- `mean_roc_curves.csv`：公共 `FPR` 加三个数据集各自的平均 `TPR`，可直接绘制三个数据集的平均 ROC。
- `mean_pr_curves.csv`：公共 `Recall` 加三个数据集各自的平均 `Precision`，可直接绘制三个数据集的平均 PR。
- `datasetN_mean_roc_pr.png/.pdf/.svg`：每个数据集的平均 ROC/PR 双面板图。

上述坐标已经是三个种子的平均值，直接用两列坐标画线即可，**不需要再次平均**。每条曲线包含 1001 个坐标点，取值为 0–1，未进行额外平滑或删点。图中阴影表示三个种子平均曲线之间的 ±1 样本标准差；只想画平均线时，可运行 `plot_mean_roc_pr.py --no-band`。需要弹出图形窗口时添加 `--show`，否则默认保存图片并打印路径。

单独绘图时，各折曲线、各个种子的平均曲线及标准差输入保持不变。默认重新训练时，对应的旧结果和平均曲线输出会被覆盖，完成全部实验后自动生成新的平均曲线图和坐标。绘图状态记录在 `batch_status.json` 的 `mean_curve_plot_status` 字段中，日志保存在 `mean_curves_plot.log`。如果只有绘图失败，已完成的指标汇总仍然有效，可用 `--aggregate-only` 重试，无需训练。

# GTCC-MDA：保留原版重训，验证集 Accuracy 选阈值

本版本以 GTCC_MDA_Multi_Seed_Val_F1_Refit 为基础，独立目录名为 GTCC_MDA_Multi_Seed_Val_Accuracy_Refit。
不使用此前取消重训的版本。原模型、损失、数据划分、默认参数和随机数调用保留，
完整外层训练集上的重训与测试分数生成代码保留。仅修改最终分类阈值来源与分类指标计算，
并增加阈值审计输出。

## 运行

双击本目录 run_all.bat，默认使用原实验的 D:\Anaconda\envs\pytorch\python.exe，
运行三个数据集、42/2024/3407三个种子、每个种子五折。也可在 PowerShell 运行：

~~~powershell
& 'D:\Anaconda\envs\pytorch\python.exe' -B -u 'E:\论文投稿\第六篇\graphormer-NAG-server-data1\GTCC_MDA_Multi_Seed_Val_Accuracy_Refit\run_experiments.py'
~~~

数据仍读取上一级的 Dataset1/2/3；本版本的结果写入本目录 results，
预处理缓存写入本目录 preprocessed。默认重新生成所选实验的结果；
--dry-run 仅查看计划，--resume 续跑配置一致的未完成批次。
若在IDE中启动，请将解释器设为原实验的PyTorch环境。

## 阈值规则

1. 原版内层训练流程不变，仍按验证AUPR选择轮数，min_delta范围内按AUC比较。
2. 在最佳轮数更新时，仅复制当时的验证预测分数和标签，不额外调用模型，
   不创建新模型，不改变随机数状态。
3. 内层训练结束后，仅根据保存的验证预测选择最大 Accuracy 阈值。
   候选仍为唯一分数升序排列后的 floor(U*j/steps) 位置，
   j=1..steps-1，默认steps=1000，共999个候选位置，可能重复；
   完全并列时选最小候选。按 score >= threshold 判正类。
4. 保留原版：从保存的原始初始化，在完整外层训练集上重新训练选定轮数，
   用原版的图输入和负采样过程产生外层测试分数。
5. 将第3步的阈值冻结并迁移到重训模型的测试分数上，计算
   Accuracy、Precision、Recall、F1。测试标签只用于最终指标计算，不参与选阈值。
6. ROC-AUC/AUPR的计算原样保留，AUPR仍为PR曲线梯形积分。

阈值来自内层模型，应用于重训模型，二者分数尺度可能不同，应在方法部分如实说明。
不得在重训后使用已纳入训练的原验证样本重新优化阈值，
也不得根据测试集指标调整阈值。

## 对照与输出

同环境、同数据、同缓存、同训练轨迹下，测试连续分数应与原版一致，
因此AUC/AUPR不因阈值修正而变化。跨库版本、硬件或非确定性计算不保证完全相同。
正式实验需使用原版相同的运行环境。

原版既有结果完整保存在 baseline_results，仅供参考；
其配置路径是原版的历史记录，不作为新版已完成结果使用。
原版预处理缓存被独立复制到 preprocessed，以复用同一批折级网络。
README_original.md与source_manifest.json记录原版说明与历史来源，
其中旧阈值协议不适用于本版本。

本版本每个 results/datasetN/seed_SEED 新增：

- classification_thresholds.csv：每折阈值、来源、最佳轮数、验证指标和迁移说明。
- validation_predictions.csv：最佳内层模型的验证标签、分数和样本索引。
- branch_contributions.csv：保留原版所有列，新增threshold、prediction及
  probability_full_precision，后者精确导出原float32分数供复核。
- experiment_config.json：新增evaluation_protocol，明确保留重训且不使用测试集优化阈值。

原版种子摘要、六项指标汇总与ROC/PR绘图继续保留。

## 验证

运行 python -B test_refit_protocol.py 进行静态与阈值检查。
添加 --smoke 将在合成小数据上分别运行原版与新版：
检查三个数据集入口的测试分数、logits、最佳轮数、AUC/AUPR逐项完全一致，
并验证新版阈值仅来自验证预测、四项分类指标使用冻结阈值。
测试输出位于 verification，检查报告为 refit_verification.json；
这些不是正式数据集的实验结果。

本版本的阈值优化目标为验证集 Accuracy，仅变更阈值选择及其测试分类指标。
当多个候选阈值的 Accuracy 完全相同，采用最小候选阈值。
单独最大化 Precision 或 Recall 可能形成退化的分类决策；对比时应同时查看四项分类指标。

已执行的短训练对照不替代完整正式实验，正式实验由使用者运行。

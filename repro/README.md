# H-OPD 第三方实验复现

目标为 [rishuray123/H-OPD 的 3592945 实验](https://github.com/rishuray123/H-OPD/blob/540452aed4040772b7d9e0103f27ae122b062e58/experiments/mopd/runs/mopd_3592945/paper_run_report.md)。配套框架为 [rishuray123/verl 的 hopd 分支](https://github.com/rishuray123/verl/tree/7796dd9a170095aa75d760ac467bf7b2343b8c45)。该实验只验证小规模训练流程，无法据此推断论文全量训练的效果。

## 本机使用

在项目根目录执行以下命令，查看已有结果。独立环境位于 `repro/.venv`。

```bash
cd repro
source .venv/bin/activate
python compare.py work/logs/mopd_20261214_214104
```

- `work/hopd-80-hf` 为第 80 步的 Transformers BF16 权重，支持 Qwen3VLForConditionalGeneration 和 AutoProcessor。
- `work/checkpoints/20261214-214059/global_step_80` 包含用于恢复的模型、优化器和数据状态。另留有第 60 步检查点。
- `work/logs/mopd_20261214_214104` 包含 metrics.jsonl、训练采样、验证输出和 TensorBoard 日志。日志含题目原文，默认只保存在本机。

## 重跑

在新工作区先准备好仓库 README 列出的四个 Parquet 文件，放入 `data/H-OPD`。从项目根目录运行以下命令。当前工作区已完成 bootstrap，重跑可跳过这一行。

```bash
cd repro
./bootstrap.sh
source .venv/bin/activate
python harness/experiments/mopd/test_hopd_mix.py
python check_loss.py
./run.sh
python compare.py
```

启动器固定使用 GPU 0、2、3，启用本地 Ray 实例，禁用在线模型下载和 W&B。学生 vLLM 使用 20% 的显存预算，两个教师各使用 28%。这些比例不限制 FSDP、优化器和其他进程的显存。每次启动都会新建检查点目录。导出时传入具体的训练步目录和一个尚不存在的输出目录，例如

```bash
python export_model.py work/checkpoints/20261214-214059/global_step_80 work/new-export
```

## 配置与本地修改

学生为 Qwen3-VL-2B-Instruct，视觉教师为 Qwen3-VL-4B-Instruct，文本教师为 Qwen3-4B-Instruct-2507。三个版本固定在 models.py。环境为 Python 3.12、PyTorch 2.9.0、vLLM 0.12.0 和定制 veRL。environment.lock 记录实际安装版本。

取原始数据前 2,048 行，打乱后每步 2 条，共 80 步、160 次采样。提示上限 2,048，回答上限 128，两个教师分别取 top-8，在并集上按熵加权，温度 0.5，反向 KL，学习率 1e-6。每 20 步保存，最终验证一次。

adapt.py 将第三方补丁应用到单独检出的 veRL，调整 NumPy 约束、按需读取训练切片、对齐验证集 extra_info.reason_effort 字段、修复填充位的无穷值相减，并移除原脚本全局清理 Ray 的操作。原始数据和根目录虚拟环境不变。

评分沿用第三方 task_reward.py。优先解析 boxed 答案，否则检查回复末尾 200 字符是否包含标准答案。单字母选项可能被误判，结果只适合与同一脚本的记录比较。汇总分按 200、200、304 条样本加权。导出模型加载时 Transformers 可能提示分词正则警告。本次核对了 2,752 条提示，分词结果和聊天模板均与原学生一致。

## 2026-12-14 实测

| 验证集 | 本次命中 | 本次得分 | 参考得分 |
|---|---:|---:|---:|
| MathVista | 49/200 | 24.50% | 25.50% |
| MathVerse | 103/200 | 51.50% | 50.00% |
| MathVision | 207/304 | 68.09% | 68.75% |
| 合计 | 359/704 | 50.99% | 51.14% |

参考记录为 360/704。本次少 1 题，相差约 0.14 个百分点。训练期间未评测初始模型，无法推算训练带来的提升。160 条生成记录中 158 条获得双教师评分，第 32、67 步各 1 条按第三方实现回退为视觉教师，参考运行也在这两步回退。全部 80 步的损失与梯度范数均为有限数值。

训练器完成训练和验证后，首次完整运行的外层脚本因残留的 cleanup 调用返回 127。已删除该调用并单测退出逻辑，没有重复训练。已核对 704 条验证输出、导出模型及进程退出情况。

## 2026-12-15 单卡全量任务

单独入口为 `full_gpu3.sh`，仅使用物理 GPU 3。学生从 Qwen3-VL-2B-Instruct 原始权重开始。训练集 54,840 条全部通过长度过滤，批量为 2，计划 27,420 步，训练一轮后验证 704 题。学习率、回答长度、教师组合和损失与 80 步实验一致。文本教师最大上下文提高到 8,192，两个教师的并发上限均为 2，视觉和文本教师分别使用 1.5 GiB 和 3 GiB KV 缓存。Ray 为学生和两个教师分别调度 0.5、0.25、0.25 张逻辑 GPU，共享同一物理卡。

从项目根目录查看当前状态和日志

```bash
python3 repro/full_status.py
tail -f repro/work/full-gpu3/console.log
```

每 250 步和最后一步保存到 `work/full-gpu3/checkpoints`，保留最近两个模型和优化器检查点。进程退出后不会自动重启。若任务意外中断，确认 3 号卡可用后，在 repro 目录运行 `./full_gpu3.sh`，默认尝试恢复最新检查点。第一个检查点写完前中断需从头训练。运行期间避免同时执行修改同一 veRL 源码的其他启动脚本。

## GPU 2、3 双卡全量训练

单卡实验在完成 104 步后中断，未保存可恢复的训练状态。双卡入口 `full_gpu23.sh` 使用独立目录 `work/full-gpu23`。首次从原始 2B 学生模型开始，后续启动优先恢复该目录中的最近检查点。每 50 步保存，保留最近两个模型和优化器状态。

启动器每分钟检查一次两张卡的空闲显存。考虑到单卡运行中学生进程曾占用约 38 GiB，且 Ray 可能将学生分配到任意一张卡，默认两卡各留出 56 GiB 后再启动。学生使用一张卡，两位教师共享另一张，实际设备由 UUID 校验。排队期间无 GPU 预留。查看进度可在仓库根目录执行

```bash
python3 repro/full_status.py
tail -f repro/work/full-gpu23/console.log
```

双卡启动器由进程锁防止重复启动。仅在没有任务运行且需要重新排队时，才执行 `cd repro && ./full_gpu23.sh`。请勿同时执行改写 veRL 文件的其他启动器。

`adapt.py` 在构造和重组多模态位置编码时指定 token 轴，避免两条序列等长时误把通道维当作变长维。可在 repro 目录用 `.venv/bin/python check_positions.py` 检查等长、不等长和单样本情况下的动态分批。

## 2026-12-16 从第 250 步恢复

第 253 步曾出现图片占位符多于视觉特征的问题。恢复入口为 `repro/recover.sh`，它要求存在全量训练的检查点。运行期间不要重复启动。使用 `python3 repro/full_status.py` 查看步数和最近完成的检查点。原始双卡日志保存在 `work/full-gpu23/mopd_20261216_062140`，首次修复后续跑日志保存在 `work/full-gpu23/mopd_20261216_124717`。

- `adapt.py` 在第三方文件覆盖完毕后运行 `fix_training.py`。学生生成时禁止视觉控制符，每条样本单独核对提示中的图片占位符数量和视觉网格合并后的特征数量。原错误日志只保留了批次总数，不能单凭它确定多出的 Token 来自哪里。
- 学生训练使用有效输入长度构造注意力掩码，回答掩码仅参与计算损失。文本教师预测第一枚回答 Token 的位置是提示末尾，预填充输出的最后一行是占位行。反向 KL 在概率下限处理后重新归一化。
- `check_alignment.py` 检查视觉特殊符号、首尾预测位置及教师融合后的 KL 和梯度。`check_loss.py` 检查填充和无效位置。`probe_checkpoint.py` 使用原第 250 步权重和四条历史回答对照注意力掩码。该检查衡量历史回答的似然，不代表验证集准确率。
- 当 GPU 2 的剩余显存不足 56 GiB 时，先用 GPU 3 训练，每 50 步保存后检查 GPU 2。满足条件时结束单卡进程并由外层脚本启动双卡任务，从刚保存的检查点接续。两个阶段均使用单个学生进程，批量保持 2。保留恢复前的第 200、250 步文件，修复后的运行另保留最近两个检查点。

## 2026-12-17 双卡 LoRA

在 repro 目录运行 `bash lora.sh` 使用物理卡 1、3。每 30 秒检查一次，双卡各有至少 48 GiB 空闲显存后启动。学生从本地 Qwen3-VL-2B-Instruct 初始化，训练语言模型注意力和 MLP 的七类投影，rank 16，alpha 32，学习率 1e-5。两个教师共享另一张卡。全量数据每批两条，共 27420 步。

训练状态用 `python3 full_status.py` 查看，日志位于 `work/lora13/console.log`。首次在第 2 步保存并重启以验证恢复，之后每 50 步保存。自动恢复仅查找 `work/lora13/checkpoints`。适配器位于 `global_step_N/actor/adapter`，恢复还需本地基座、优化器和训练状态。请勿同时运行其他会改写 veRL 的启动器。

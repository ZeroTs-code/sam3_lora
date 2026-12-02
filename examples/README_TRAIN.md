# SAM3 LoRA 交付文档（examples 目录）

本目录是 SAM3 LoRA 训练 / 验证评测 / 阈值调优的完整交付代码，运行环境为 Ascend NPU 服务器
（依赖 torch + torch_npu，CANN；base 权重 `sam3.pt`；sam3 源码包）。

---

## 1. 目录结构与文件功能

```
examples/
├── configs/                          # 全部 YAML 配置
│   ├── full_lora_npu.yaml            # 训练主配置（从头训 / 长轮数）
│   ├── full_lora_npu_finetune.yaml   # 续训配置（低 LR 短轮数精调）
│   ├── gradio_inference.yaml         # 推理后处理配置（NMS/门控/缩图等）
│   ├── translation.yaml              # 中文类名 → 英文 prompt 映射
│   ├── tool_name_mapping.yaml        # 工具名规范化映射
│   ├── small_tools_whitelist.yaml    # 小目标工具白名单（滑窗补检相关）
│   ├── always_priority_negatives.yaml# 负采样：永远优先名单
│   ├── hard_negative_groups.yaml     # 负采样：易混类分组名单
│   └── exclude_from_negatives.yaml   # 负采样：排除名单（训练与评测共用同一份）
├── thresholds/
│   └── class_thresholds_unified_k1k8.json  # 生产按类阈值（K1+K8 统一）
├── training/
│   ├── train_sam3_lora_npu.py        # 训练入口（单卡 / DDP 多卡自动切换）
│   ├── _bootstrap_sam3.py            # sam3 包导入引导（路径探测见 §2）
│   ├── forbid_loss.py                # T2 易混类禁区损失
│   └── neg_query_sampling.py         # 负 FindQuery 采样（confuse-first）
├── infer/
│   ├── inference_engine.py           # 推理引擎（六步链：缩图→autocast→多提示词→门控/阈值/面积→滑窗→NMS）
│   ├── sam3_gradio_inference.py      # NMS / 掩码工具与后处理参数解析
│   ├── sam3_tile_refine.py           # 滑窗补检（tile refine）
│   ├── zh_en_prompt_map.py           # 中文类名转英文 prompt
│   ├── eval_golden_v8.py             # 验证评测入口（真引擎逐图评测）
│   ├── dump_candidates.py            # 阈值调优第 1 步：真引擎低阈值采集候选缓存
│   ├── replay_eval.py                # 阈值调优校验：CPU 回放缓存，与真引擎对拍
│   ├── tune_class_thresholds_v2.py   # 阈值调优第 2 步：坐标下降（单缓存 / 多 K 联合）
│   └── run_tune_pipeline.py          # 一站式流水线：dump + tune 一键跑完
├── lora_layers.py                    # LoRA 注入 / 权重加载（含 NPU 修复）
└── npu_utils.py                      # NPU 设备解析 / autocast
```

---

## 2. 环境与路径解析（优先级）

### 2.1 路径解析优先级链

| 项目 | 解析顺序（先命中先用） |
|---|---|
| sam3 源码包 | 环境变量 `SAM3_PKG_PATH` → `/root/sam3` → 从本包向上探测 `server_code/sam3` |
| base 权重 sam3.pt | YAML `model.checkpoint_path` → 环境变量 `SAM3_CHECKPOINT_PATH` → `./sam3.pt` → `/root/sam3_config/models/sam3.pt` |
| BPE 词表 | 环境变量 `SAM3_BPE_PATH` → 本包 assets → sam3 包内 assets |
| 推理后处理参数 | 环境变量 `SAM3_*`（逐项） → `gradio_inference.yaml` → 代码硬编码兜底 |
| 后处理配置文件本身 | 环境变量 `SAM3_INFERENCE_CONFIG` → `examples/configs/gradio_inference.yaml` |
| 按类阈值文件 | 环境变量 `SAM3_CLASS_THRESHOLDS_FILE` / 各脚本 `--thresholds` → `thresholds/class_thresholds_unified_k1k8.json` |
| LoRA 续训起点 | CLI `--resume-lora` → YAML `training.resume_lora` |
| 训练数据目录 | CLI `--data-dir` → YAML `training.data_dir` |

### 2.2 NPU 环境要点

- **ASCEND_RT_VISIBLE_DEVICES**：须在执行训练脚本前配置正确的可见设备（脚本不会修改该环境变量）；
  单卡训练使用第一张可见卡（重映射为 npu:0），torchrun 多卡须给全所有卡。
- **fp32 固定**：CANN 的 bf16 算子会溢出成 NaN，训练对非 cuda 设备强制 FP32。
- **分 trunk 防 OOM**：`training.max_queries_per_trunk`（NPU 专有键），单图 query 总数超过该值时切分前向。
- **显存不足时依次尝试**：降低 `max_queries_per_trunk` → 使用 pipeline 并行训练（支持更大的 `max_queries_per_trunk` 48）。

---

## 3. 训练：`training/train_sam3_lora_npu.py`

### 3.1 命令行参数

| 参数 | 类型 / 默认 | 说明 |
|---|---|---|
| `--config` | str，默认 `examples/configs/full_lora_npu.yaml` | 训练 YAML 配置路径 |
| `--resume-lora` | PATH，默认无 | 加载已有 LoRA 权重续训；省略 = 从头训。**覆盖 YAML `training.resume_lora`** |
| `--data-dir` | DIR，默认无 | 数据集根目录（须含 `train/_annotations.coco.json`，可选 `valid/`）。**覆盖 YAML `training.data_dir`**，换数据集无需改 YAML |
| `--device` | int 列表，默认无 | NPU 卡号。**缺省时取 `ASCEND_RT_VISIBLE_DEVICES` 的第一个卡号**（单卡）。脚本不会设置该环境变量，须在执行前配置好；单卡实际使用第一张可见卡（npu:0）。多值触发脚本内自动转 torchrun DDP |
| `--master_port` | int，默认 29500 | DDP 主端口 |
| `--local_rank` | int，默认 -1 | torchrun 自动注入，无需手填 |

### 3.2 用法示例

```bash
# 从头训（单卡，先配置可见设备）
ASCEND_RT_VISIBLE_DEVICES=2 python3.11 examples/training/train_sam3_lora_npu.py \
    --config examples/configs/full_lora_npu.yaml \
    --data-dir /workspace/data/custom_dataset

# 续训（低 LR 精调配置 + 指定起点权重 + 换数据集）
ASCEND_RT_VISIBLE_DEVICES=2 python3.11 examples/training/train_sam3_lora_npu.py \
    --config examples/configs/full_lora_npu_finetune.yaml \
    --resume-lora /workspace/data/train_logs/lora_out_example/epoch_8_lora_weights.pt \
    --data-dir /workspace/data/custom_dataset/dataset_continue

# 多卡 DDP（torchrun，ASCEND_RT_VISIBLE_DEVICES 须给全所有卡）
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \
    examples/training/train_sam3_lora_npu.py --config examples/configs/full_lora_npu.yaml

# 多卡 DDP 后台执行（nohup）
nohup torchrun --nproc_per_node=2 examples/training/train_sam3_lora_npu.py \
  --config examples/configs/full_lora_npu_finetune.yaml \
  --data-dir /workspace/data/custom_dataset/dataset_continue \
  --resume-lora /workspace/data/train_logs/lora_out_example_1card/epoch_8_lora_weights.pt \
  > /workspace/data/train_logs/logs/train_lora_resume_example.log 2>&1 &
```

### 3.3 训练 YAML 关键配置说明

`full_lora_npu.yaml`（训练主配置）与 `full_lora_npu_finetune.yaml`（续训精调）仅以下键不同，其余完全一致。

**环境路径（部署时按实际环境修改）**

| 键 | 主配置 | finetune | 说明 |
|---|---|---|---|
| `model.checkpoint_path` | /root/sam3_config/models/sam3.pt | 同 | base 权重路径（优先级链见 §2.1） |
| `training.data_dir` | /workspace/data/custom_dataset | .../dataset_continue | 数据目录；CLI `--data-dir` 优先 |
| `output.output_dir` | /workspace/data/train_logs/lora_out_example | .../lora_out_finetune_example | 权重输出目录；文件名不含 run 标识，不同实验必须用不同目录，否则互相覆盖 |

**两配置差异项**

| 键 | 主配置 | finetune | 说明 |
|---|---|---|---|
| `training.learning_rate` | 5e-5 | **1e-5** | 续训用低 LR，满血 LR 会把已收敛模型踢出盆地 |
| `training.warmup_steps` | 100 | **0** | 续训权重已收敛，无需 warmup |
| `training.num_epochs` | 20 | **4** | 总轮数（cosine 周期同步） |
| `training.save_epochs` | [2,4,...,20] | **[1,2,3,4]** | 逐轮里程碑快照（1-based），实际控制保存的唯一键 |
| `training.early_stopping_patience` | （未配，脚本默认 8） | **2** | 3-MA val_loss 连续 N 轮不降即早停 |

### 3.4 训练输出物（写入 `output.output_dir`）

| 文件 | 说明 |
|---|---|
| `last_lora_weights.pt` | 最后一轮权重（每轮覆盖） |
| `best_lora_weights.pt` | 内建 best 判据（3-MA val_loss）产物，与验证实测结论可能相反，**不建议直接采用** |
| `epoch_N_lora_weights.pt` | 命中 `save_epochs` 的里程碑快照（N 为 1-based 轮数），用于逐轮验证（§4）选峰值 |

单快照 fp32 约 143MB（rank 32 可训练参数约 35.77M），10 个快照约 1.4GB。

---

## 4. 验证评测：`infer/eval_golden_v8.py`

真引擎（含滑窗补检、掩码 NMS、存在性门控）逐图评测 LoRA 权重在验证集上的漏检/误检。

### 4.1 用法示例

```bash
nohup python3.11 examples/infer/eval_golden_v8.py --val-data-dir /workspace/data/custom_dataset/valid_dataset --weights /workspace/data/train_logs/lora_out_example/last_lora_weights.pt \
--config examples/configs/full_lora_npu_finetune.yaml --thresholds examples/thresholds/class_thresholds_unified_k1k8.json --full-plan-negatives 1 8 --seed 42 \
--output /workspace/data/train_logs/eval_example/valid_output.log > /workspace/data/train_logs/logs/validate_all.log 2>&1 &
```

### 4.2 命令行参数

**模型与数据**

| 参数 | 默认 | 说明 |
|---|---|---|
| `--val-data-dir` | **必填** | 验证数据目录（含 COCO json 与图片） |
| `--annotations-file` | 空 | COCO 标注文件名或路径（默认 `_annotations.coco.json`） |
| `--weights` | **必填** | LoRA 权重 .pt |
| `--config` | full_lora_npu.yaml | LoRA 结构配置（与训练同一份，结构须对上） |
| `--thresholds` | thresholds/class_thresholds_unified_k1k8.json | 按类阈值 JSON |
| `--base-checkpoint` | DEFAULT_BASE_CHECKPOINT | base 权重（§2.1 优先级链） |
| `--bpe-path` | DEFAULT_BPE_PATH | BPE 词表 |
| `--device` | 自动 | npu/cuda/cpu |
| `--use-base-model` | 关 | 对照实验：不加载 LoRA |
| `--num-samples` | 全部 | 只评前 N 张（调试） |

**输出**

| 参数 | 默认 | 说明 |
|---|---|---|
| `--output` | docs/eval_golden_v8.log | 文本报告；多 K 时自动加 `_k1`/`_k8` 后缀 |
| `--json-output` | 跟随 --output 换 .json | 机器可读结果（可作回放对拍基线） |
| `--label` | lora_v8 | 报告标签 |

**语言映射**

| 参数 | 默认 | 说明 |
|---|---|---|
| `--translation` | configs/translation.yaml | 中文类名映射 |
| `--tool-mapping` | configs/tool_name_mapping.yaml | 工具名映射 |
| `--zh-to-en` | auto | auto=检测到中文才转；on=强制；off=不转 |

**推理口径**

| 参数 | 默认 | 说明 |
|---|---|---|
| `--default-threshold` | 0.55 | 未按类命中时的回退阈值 |
| `--internal-confidence` | 0.05 | 引擎内部低阈值 |
| `--max-image-side` | 引擎值 | 覆盖缩图最长边 |
| `--no-tile-refine` | 关 | 关闭滑窗补检（与回放对拍时须开） |
| `--allow-maskless-boxes` | 关 | 诊断用：NMS 保留无 mask 框（正式评测勿开） |
| `--box-nms` | 关 | 调参快路径：仅框 NMS（默认掩码 NMS，与线上一致） |
| `--verbose-infer` | 关 | 逐图打印六步漏斗与 miss/false 明细 |

**full-plan 负采样（模拟全计划清单干扰）**

| 参数 | 默认 | 说明 |
|---|---|---|
| `--full-plan-negatives` | `1 8` | 每图抽 N 个本图未出现的类作干扰（0=关闭）；**可传多个 K，各跑一轮各出报告** |
| `--full-plan-pool-from-annotations` | 关 | 负类池仅用当前标注 categories（默认 translation.yaml 全量） |
| `--seed` | 42 | 抽样种子（与 image_id 组合，可复现） |
| `--always-priority-negatives` | configs/always_priority_negatives.yaml | 永远优先名单 |
| `--hard-negative-groups` | configs/hard_negative_groups.yaml | 易混类分组 |
| `--exclude-from-negatives` | configs/exclude_from_negatives.yaml | 排除名单（与训练侧同一份） |
| `--always-priority-weight` | 3.0 | 优先名单抽样权重 |
| `--hard-negative-weight` | 3.0 | 易混组抽样权重 |

**滑窗覆盖**

| 参数 | 默认 | 说明 |
|---|---|---|
| `--tile-min-threshold` | DEFAULT_TILE_MIN_THRESHOLD | 滑窗最低阈值 |
| `--tile-size` / `--tile-overlap` | 配置值 | 窗口边长 / 重叠率 |
| `--tile-min-image-side` | 配置值 | 最长边 ≥ 该值才启用滑窗（默认 1280） |
| `--tile-source-max-side` | 配置值 | 滑窗源图最长边 |

### 4.3 指标与验收门禁

| 指标 | 含义 |
|---|---|
| `miss_rate` | 漏检率（验证目标未被检出） |
| `false_rate` | 误检率（检出框无对应验证） |
| `score` | 1 − 0.6·miss − 0.4·false（报告排序用） |
| `target_score` | 1 − 0.25·miss − 0.75·false（**调优目标函数**） |
| `image_success_rate` | 整图全对率 |

**双门禁（promote_ok）**：漏检 ≤ 5% 且 误检 ≤ 1%，两者同时满足才可晋级生产阈值。

---

## 5. 阈值调整

### 5.1 三级链设计

```
① dump_candidates.py     真引擎低阈值(0.05)采集候选缓存
        │                 （关 gate / 关 tile / 短路 NMS / 关面积过滤，存 pre_nms+pre_area 候选）
        ▼
② replay_eval.py         CPU 回放校验：--compare 对拍真引擎 .json，逐图 diff=0 才算回放器可信
   tune_class_thresholds_v2.py   坐标下降调优（单缓存 或 多 K 联合）
        ▼
③ eval_golden_v8.py      最终阈值回真引擎复核（含滑窗补检）——回放不含 tile，此步不可省
```

**回放限制**：回放阈值必须 ≥ 采集期 `dump_confidence`（0.05）；回放不含滑窗补检；掩码 NMS 需缓存含 mask。

### 5.2 一站式流水线（推荐）：`infer/run_tune_pipeline.py`

串联 dump + tune，一条命令直接产出统一阈值文件。

```bash
python3.11 examples/infer/run_tune_pipeline.py \
    --val-data-dir /workspace/data/custom_dataset/valid_dataset \
    --weights /workspace/data/train_logs/lora_out_finetune_example/epoch_2_lora_weights.pt \
    --work-dir /workspace/data/tune_run_ep2
# 产物：<work-dir>/class_thresholds_unified.json + tune_joint.log + tune_joint.json
# 缓存：<work-dir>/dump_k1/、dump_k8/
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--val-data-dir` | **必填** | 验证数据目录 |
| `--weights` | 空 | LoRA 权重（`--use-base-model` 时可省） |
| `--config` | full_lora_npu.yaml | LoRA 结构配置 |
| `--use-base-model` | 关 | 用基座模型 |
| `--device` | 自动 | 推理设备 |
| `--work-dir` | **必填** | 工作目录：缓存 / 报告 / 统一阈值均输出于此 |
| `--k-values` | `1 8` | 负采样 K 列表；**单个 K 走单缓存调优，多个走联合调优** |
| `--seed` | 42 | 负采样种子（与 eval_golden_v8 同参） |
| `--dump-confidence` | 0.05 | 采集低阈值 = 回放阈值下界 |
| `--annotations-file` | 自动 | 验证标注文件名 |
| `--num-samples` | 全部 | 只用前 N 张（调试） |
| `--skip-dump` | 关 | 跳过采集，复用 `<work-dir>/dump_k<N>` 已有缓存只重调优 |
| `--thresholds` | 引擎默认 | 基线阈值（调优起点） |
| `--gate-penalty` | 联合=50 / 单缓存=0 | 门禁违约惩罚权重 |
| `--max-rounds` | 8 | 坐标下降最大轮数 |
| `--thresholds-out` | `<work-dir>/class_thresholds_unified.json` | 统一阈值输出路径 |
| `--dump-extra` | 空 | 透传给 dump_candidates.py 的额外参数（引号包裹） |
| `--tune-extra` | 空 | 透传给 tune_class_thresholds_v2.py 的额外参数 |

### 5.3 候选采集：`infer/dump_candidates.py`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--val-data-dir` / `--weights` / `--output-dir` | **必填** | 验证数据目录 / LoRA 权重 / 缓存输出目录 |
| `--annotations-file` / `--config` / `--base-checkpoint` / `--bpe-path` / `--device` / `--use-base-model` | 同 eval_golden_v8 | 模型与数据 |
| `--translation` / `--tool-mapping` / `--zh-to-en` | 同上 | 语言映射 |
| `--inference-config` | gradio_inference.yaml | 后处理配置 |
| `--max-image-side` | 引擎值 | 覆盖缩图最长边 |
| `--dump-confidence` | 0.05 | 模型侧低阈值 = 采集下界；回放阈值必须 ≥ 该值 |
| `--no-masks` | 关 | 不存 mask RLE（缓存极小，但回放只能走 `--box-nms`） |
| `--max-cands-per-prompt` | 100 | 每图每 prompt 最多保留候选数（0=不限；截断低分尾部，回放无损） |
| `--full-plan-negatives` | 8 | 每图缺席负类数 K（**一个缓存只对应一个 K**；多 K 需分别采集） |
| `--full-plan-pool-from-annotations` / `--seed` / 三个负采样名单 / 两个权重 / `--num-samples` | 同 eval_golden_v8 | 负采样口径必须与评测一致 |

输出：`meta.json`（含 `nms_stage=pre_nms`、`area_stage=pre_area`、`full_plan_negatives`、`dump_confidence` 等，回放校验用）+ 每图候选缓存。

### 5.4 阈值调优：`infer/tune_class_thresholds_v2.py`

两种模式（互斥）：

- **单缓存模式** `--cache-dir PATH`：对单个 K 的缓存调优，`--gate-penalty` 默认 0（只优化 target_score）。
- **联合调优模式** `--cache NAME=PATH`（可多次）：多 K 缓存联合坐标下降，`--gate-penalty` 默认 50，
  **直接产出唯一统一阈值文件**（不生成单侧中间文件）。目标函数 = Σ各缓存 (1 − 0.25·miss − 0.75·false − gate_penalty·门禁违约量)。
  多起点（production 基线 / 各侧单独解 / max_sides / min_sides）分别联合下降，取 joint_obj 最优。

```bash
# 联合调优（K1+K8 一套统一阈值）
python3.11 examples/infer/tune_class_thresholds_v2.py \
    --cache K1=/data/tune_run/dump_k1 --cache K8=/data/tune_run/dump_k8 \
    --thresholds-out /data/tune_run/class_thresholds_unified.json
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--cache-dir` | 无 | 单缓存模式：dump 输出目录（与 `--cache` 互斥） |
| `--cache NAME=PATH` | 无 | 联合模式：可多次，如 `--cache K1=... --cache K8=...` |
| `--thresholds` | unified_k1k8.json | 基线阈值（调优起点，不会被修改） |
| `--default-threshold` | 0.55 | 回退阈值 |
| `--val-data-dir` | 取 meta 记录 | 验证数据目录（服务器路径需本地覆盖时指定） |
| `--translation` / `--tool-mapping` | 默认配置 | 须与采集期一致 |
| `--full-plan-negatives` | 采集期 K | 回放 K 覆盖，只能 ≤ 采集期 K |
| `--threshold-grid` | 自动 | 阈值档位网格（默认与基线阈值中 ≥ dump_confidence 的值取并集） |
| `--no-extend-grid` | 关 | 不把基线值并入网格（可能劣于基线，不推荐） |
| `--max-rounds` | 8 | 坐标下降最大轮数 |
| `--gate-penalty` | 单缓存=0 / 联合=50 | 硬门禁违约惩罚：目标函数减 W·(max(0,miss−5%)+max(0,false−1%))；W≫0.75 时近似「先入可行域再优化分数」 |
| `--sweep-shift [LO HI STEP]` | 无 | 诊断模式：全局平移扫描打印 (miss,false) 前沿后退出（默认 -0.20 0.30 0.01） |
| `--num-samples` | 全部 | 只用前 N 张（调试） |
| `--box-nms` | — | 本脚本仅实现掩码通道，指定则报错退出 |
| `--allow-maskless-boxes` | 关 | 与真引擎基线同开同关 |
| `--no-gate` | 关 | 消融：关闭存在性门控 |
| `--verify-only` | 关 | 只用基线阈值回放一遍出报告，不调优 |
| `--compare` | 空 | 对拍基线 .json（eval_golden_v8 / replay_eval 的 --json-output），逐图 diff 全 0 返回 0 否则返回 2 |
| `--output` / `--json-output` | docs/tune_class_thresholds_v2.log | 报告输出 |
| `--thresholds-out` | `<output 主干>_class_thresholds.json` | 输出阈值 JSON（不覆盖基线） |

**输出阈值文件**除各类阈值外，含 `_` 前缀元数据键：`_mode`（joint/single）、`_start`、`_joint_obj`、
`_gate_penalty`、`_base_thresholds`，以及每侧 `_cache_k1` / `_miss_rate_k1` / `_false_rate_k1` / `_gate_k1` 等，便于审计。

### 5.5 回放校验：`infer/replay_eval.py`

CPU 快速回放缓存，用于 ① 校验回放器与真引擎逐图一致、② 快速试阈值。

| 参数 | 默认 | 说明 |
|---|---|---|
| `--cache-dir` | **必填** | dump_candidates.py 输出目录 |
| `--thresholds` | unified_k1k8.json | 按类阈值 JSON（类名键 strip+lower） |
| `--default-threshold` | 0.55 | 回退阈值 |
| `--box-nms` | 关 | 框 NMS 快路径（默认掩码 NMS，需缓存含 mask） |
| `--allow-maskless-boxes` | 关 | 与真引擎基线同开同关 |
| `--no-gate` | 关 | 消融：关闭存在性门控回放 |
| `--full-plan-negatives` | 采集期 K | 只能 ≤ 采集期 K（采样前缀一致，K=8 缓存可回放 K=1） |
| `--translation` / `--tool-mapping` | 默认配置 | 须与采集期一致 |
| `--output` / `--json-output` | docs/replay_eval.log | 报告输出 |
| `--num-samples` | 全部 | 调试 |
| `--val-data-dir` | 取 meta 记录 | 覆盖缓存 meta 中的验证数据目录（本地复跑缓存时用） |
| `--compare` | 空 | 对拍 eval_golden_v8 基线 .json（需 `--no-tile-refine` 同阈值同通道），diff 全 0 返回 0 否则 2 |

---

## 6. 推理后处理配置：`configs/gradio_inference.yaml`

| 键 | 值 | 说明 |
|---|---|---|
| `cross_class_box_iou` | 0.7 | 跨提示词框 NMS IoU（同一物体被多类命中时保留更高分；越大越宽松） |
| `min_mask_area_ratio` | 0.0002 | 最小掩膜面积占比（过滤噪声小块；0=关闭） |
| `multi_prompt_nms_iou` | 0.7 | 多提示词掩码 NMS IoU |
| `multi_prompt_max_detections` | 100 | 单图最大检测数 |
| `nms_mask_max_side` | 288 | NMS 用 mask 缩放最长边 |
| `prompt_presence_gate` | true | 提示词存在性门控开关 |
| `prompt_presence_gate_threshold` | 0.55 | 门控阈值 |
| `max_image_side` | 1920 | 推理前缩图最长边（0=不缩图） |

覆盖优先级：**环境变量 `SAM3_*` > 本文件 > 代码硬编码兜底**；
`SAM3_INFERENCE_CONFIG` 可整体切换到其它配置文件。

其余配置：`translation.yaml`（中文类名→英文 prompt）、`tool_name_mapping.yaml`（工具名规范化）、
`small_tools_whitelist.yaml`（小目标白名单）、三个负采样名单 YAML（训练与评测**共用同一份**，改名单须两侧同步重跑）。

---

## 7. 典型工作流

```bash
# ① 训练（save_epochs 逐轮存快照）
ASCEND_RT_VISIBLE_DEVICES=2 python3.11 examples/training/train_sam3_lora_npu.py \
    --config examples/configs/full_lora_npu_finetune.yaml \
    --resume-lora .../epoch_8_lora_weights.pt --data-dir /workspace/data/custom_dataset/dataset_continue

# ② 逐 epoch 验证评测选峰值（不要信 best_lora_weights.pt）
for ep in 1 2 3 4; do
  python3.11 examples/infer/eval_golden_v8.py \
      --val-data-dir /workspace/data/custom_dataset/valid_dataset \
      --weights /workspace/data/train_logs/lora_out_finetune_example/epoch_${ep}_lora_weights.pt \
      --output docs/golden_ep${ep}.log
done

# ③ 对选中权重做 K1+K8 联合阈值调优（一站式）
python3.11 examples/infer/run_tune_pipeline.py \
    --val-data-dir /workspace/data/custom_dataset/valid_dataset \
    --weights .../epoch_2_lora_weights.pt \
    --work-dir /workspace/data/tune_run_ep2

# ④ 新阈值回真引擎复核（回放不含滑窗，此步必做）
python3.11 examples/infer/eval_golden_v8.py \
    --val-data-dir /workspace/data/custom_dataset/valid_dataset \
    --weights .../epoch_2_lora_weights.pt \
    --thresholds /workspace/data/tune_run_ep2/class_thresholds_unified.json

# ⑤ 门禁达标（漏检≤5% 且 误检≤1%）→ 替换 thresholds/class_thresholds_unified_k1k8.json 上生产
```

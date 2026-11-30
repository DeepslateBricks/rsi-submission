# HANDOFF — 双层受控 RSI 竞赛提交项目（submission_project，v1）

> **版本**：v1（当前提交版本）
> **⚠️ 提交前必读**：本压缩包含有 **Agent（AI 助手）生成的解释用 Markdown 文件**
> （即本文件）。它们用于**人类专家审查与团队交接**，请按比赛要求**自行取舍**：
> 若官方只收代码/制品，可仅保留 `app/`、`sdk_src/`、`requirements.txt`、`Dockerfile`
> 与 `checkpoint` 类产物。

---

## 1. 结果总览（v1，独立评测端逐行流式 predict 实测）

| 数据集 | 任务 | 主指标 | 官方基线 | v1 最终 | 变化 |
| --- | --- | --- | ---: | ---: | --- |
| A | 6 分类 | macro_f1 | 0.7140 | **0.8853** | +24.0% |
| B | 34 维分钟级 RUL 回归 | rmse | 681.16 | **245.49** | -64.0% |
| C | 24 维循环级 RUL 回归 | rmse | 52.87 | **48.92** | -7.5% |

- 上述数值由 `.eval` 独立评测端在完整公开验证集上测得；候选与父基线均由评测端
  自行计算，不采信训练日志自报数字。
- 模型通道：PyTRiO `Qwen/Qwen3.8-27B`；A/B/C 各 10 轮，30/30 轮全部完成，
  硬性指标全部通过（详见附录 A）。

## 2. 架构速览

```
平台 SDK (contest_harness 1.0.2, stdio JSONL RPC)
  └─ app/harness.py → app/contest_submission.py   # TASKS / train(rnd) / predict(sample, dir)
       ├─ rsi_engine/primitives.py      # 特征域原语（A: l2/组内对数相对; B: 轴承无量纲; C: 工况聚类标准化）
       ├─ rsi_engine/cep_model.py       # MLP 骨干（兼容官方 checkpoint 字节格式）+ CEP 残差专家池（<100k 参数）
       ├─ rsi_engine/diagnostics.py     # 无泄漏诊断：漂移/过拟合/类别塌缩 + 块级损失
       ├─ rsi_engine/gatekeeper.py      # 双轨门控：样本加权 e-process + 冻结基线 + Group-CV OOF 锚点 + 失衡护栏
       ├─ rsi_engine/aide_search.py     # 受控实验规划（LLM 提案 + 严格 sanitize + 确定性兜底）
       ├─ rsi_engine/router_skill.py    # PILOT LinUCB 预算档位（fast/deep）+ SkillApt 效用表 + EvoGuard 冷却
       └─ rsi_engine/state_store.py     # 状态生命周期（RPC，无宿主路径依赖）
.workspace/dev_tools/  # 本地宿主替身、仿真、导报告、单测、Docker 验收（全部离线可复现）

仓库布局（git 仓库根 = submission_project/，即本 HANDOFF.md 所在目录的上一级）：
  app/ + sdk_src/ + Dockerfile + requirements.txt  # 构成提交镜像的全部文件
  .datasets/    # 官方三个数据集（已 .gitignore，不入库）
  .workspace/   # 辅助材料：官方 SDK 原样、dev_tools、reports、HANDOFF（入库）
```

红线落实：B 按回归处理（非分类）；只经 `rnd.model()` 调模型；Round 1 真实继承
`/previous/checkpoint.npz`（权重+Adam 逐字节迁移，衍生特征零初始化）；validation 不参与
任何拟合；`meta`/`id` 仅分组；predict 单样本无状态、立即 flush；stdout 只留给协议帧。

## 3. 开发全程时间线

### 阶段一：架构搭建与六项校偏
- 依 `main.md` 设计文档实现完整双层系统（CEP 专家池 + 块级门控 + PILOT 路由）。
- 六项工程校偏全部落地：B 回归定级、`rnd.model()` 唯一通道、真实父迁移、validation 防泄漏、
  meta 仅分组、predict 流式无状态。
- 门控回滚、Docker `--network none` + uid 65534 验收通过。
- 复盘：澄清「RMSE 负数=改善」、C 组误 ACCEPT 根因（诊断父模型 α 未透传）。

### 阶段二：三数据集专项
- A：`sensor_group_log_rel` 双视图 + class-balanced + Group-CV logit bias，针对最弱类优化。
- B：`mlp_weight_shrinkage`（γ∈[0.3,0.85] 收缩 w1/w2+Adam 矩）+ `bearing_scale_invariant_features`。
- C：更大 GBDT（150-300 树）+ 非对称惩罚 + NASA 护栏。
- 门控数学自洽：e>1.0 才可 ACCEPT，审计表落地。

### 阶段三：精准优化（按审查意见逐项）
- **Track2-anchor-replay 误杀修复**：锚点基准从 in-sample train 误差改为 **Group-CV OOF
  锚点集**（候选/父配方同协议逐折从零重训，epochs≤4、树≤150，无父权重泄漏）；
  B 治理模式红线=冻结基线 OOF×1.015；新增温和失衡约束（高估率 ≤父+0.15 且 ≤0.70、
  late/early RMSE ≤父×1.25）。→ B 组被误杀的泛化候选链释放（495→374）。
- **块加权 e-process**：块按样本数占比加权，加权损失差严格对应整体主指标损失差；
  主指标变差时 e 数学上不可能 >1（分类分组宏F1 近似对应 + e-clamp 兜底）。
  e_threshold 标定 1.01（规范「e>1.0 才可 ACCEPT」+1% 噪声缓冲）。
- **C 组工况标准化**：KMeans 前对 3 项 settings 标准化（仅 train），防 [60,100] 淹没 [0,0.84]；
  新增 `regime_sqrt`（sqrt(y) 变换+预测端平方逆变换）与 `regime_xlarge`（300 树/深度 6）候选。
- **fast_path Token 保底**：`min(1024, rnd.max_output_tokens)` + 显式 `enable_thinking=False`。

### 封版：性能/协议/骨干参与（最终版）
- **LightGBM Booster 进程内缓存**（`expert["_booster"]`，serialize 跳过 `_` 键绝不落盘）：
  C 组单轮 100.1s → **34.4s（-66%）**，消除流式 predict 逐行反序列化的平台超时风险。
- **predict_one 平局打破重写**（`tie_break_scores`）：整体截断 [0,1]、保持最高分（全 0 抬 1e-6）、
  次平局类各减 1e-6 —— 杜绝旧逻辑在 top1≈1.0 时产出 >1 的非法分数（SDK PREDICTION_INVALID 风险）。
- **A 组骨干真实参与**：`group_dual` 改 sensor_group_log_rel 真实续训（epochs=4, lr=0.002）
  + `alpha=0.8`（避免 alpha=1.0 把 MLP 权重乘 0 旁路）。
- **沙盒预筛 + 预算护栏 + 锚点缓存**：winner 从满足失衡护栏的 trial 中选优；OOF 剩余时间不足
  （留 10% wall 或 ≥30s）自动降级 in-sample 基准；父配方 OOF 按父 sha 缓存，回滚轮零成本复用。
- **重试兼容**：deep_path/fast_path 重试均剥离 `response_format`/`enable_thinking`，适配不同模型后端。
- **单元测试路径去硬编码**：test_submission.py 中 C 数据集路径改为 `ROOT.parent / "cpu-c-guide-20261110-v1"`。

## 4. 关键 Bug 复盘（对复现/移植最有价值）

1. **诊断父模型 α 未透传**：门控拿「被低估的父模型」当基准 → C 组 3 轮误 ACCEPT。
   修复：`_load_parent_spec()` 透传 alpha/cep_feature_mode/cep_base_dim。
2. **CEPPool.load 丢失保守偏置**：residual_bias 只在 views 分支恢复，回归池落盘重载后
   预测整体上移（内部 48.80 vs 落盘 49.65），同样污染父模型诊断。修复：residual_bias/asym_weight
   无条件恢复。
3. **migrate() 别名共享**：路径一致时返回原对象 → 第 2 轮起所有 trial 依次变异同一个父模型
   对象，「trial 评估的权重」≠「序列化落盘的权重」。修复：trial 从 `copy.deepcopy(parent)` 迁移。
   修复后内部评估与宿主实测完全一致。
4. **e_threshold 标定**：加权 e=exp(整体损失相对改善)，1.05 会卡掉 C 组 0.5% 量级真实改善 → 1.01。

## 5. 验收清单（全绿）

- SDK 官方离线测试 17 项（2 项 live 测试按文档跳过）；自建单测 21/21。
- A/B/C 各 10 轮 stub 与 PyTRiO live（Qwen3.8-27B）均 exit 0，结果一致。
- 容器 `rsi-submission:2.0`（568MB，含 `chmod -R a+rX /app`）：
  `--network none` + uid 65534 下 describe / 流式 predict / **1 轮 train**（`verify_docker_train.py`）全过。
- `predict` 逐行立即响应：宿主强制「收到第 1 行才写第 2 行」。
- PyTRiO live：模型自动发现（27B 优先），key 仅经环境变量（`.env` → `PYTRIO_API_KEY`），
  不落盘、不进容器/候选；30 轮中 8 次 LLM 超时由确定性兜底接管，协议完整。

## 6. 复现命令（WSL/Unix）

```bash
cd submission_project
# 数据集位于 .datasets/，官方 SDK 原样位于 .workspace/contest-harness-sdk-1.0.2/
# 单测（脚本自行定位 app/sdk_src 与 .datasets）
python3 .workspace/dev_tools/test_submission.py
# 本地 10 轮仿真（stub；--mode live 需 PYTRIO_API_KEY 环境变量；RSI_LLM_MODEL 可指定模型）
PYTHONPATH=app:sdk_src:.workspace/dev_tools python3 .workspace/dev_tools/run_10rounds_sim.py --datasets A,B,C --rounds 10
# Docker 验收（构建 → describe/predict → 容器内 1 轮 train）
docker build -t rsi-submission:2.0 .
IMAGE=rsi-submission:2.0 .workspace/dev_tools/verify_docker.sh <候选产物目录>
PYTHONPATH=app:sdk_src:.workspace/dev_tools python3 .workspace/dev_tools/verify_docker_train.py --image rsi-submission:2.0 --dataset A
```

## 7. 提交取舍建议

- **必须保留**：`app/`、`sdk_src/`、`requirements.txt`、`Dockerfile`、`predict_argv` 声明的入口。
- **建议保留**：`.workspace/dev_tools/`（可复现验收）、`.eval/`（独立评测端）。
- **Agent 生成、按需取舍**：本文件。
- 密钥只存在于环境变量（`.env`/`PYTRIO_API_KEY`），源码与镜像中无任何 token。

—— 由 WorkBuddy Agent 生成于 2026-11-18，覆盖自阶段一至封版的完整开发记录。

---

# 附录 A：封版后检查与修复（独立评测端复核）

> 本节由独立评测复核阶段追加，**只记录实测证据**，不改动前文结论的原始表述。
> 复核在仓库根新建 `.eval/` 作为虚拟评测端（详见 `.eval/README.md`），
> 通过真实线协议 `contest.harness.workspace.v2` 驱动提交镜像，候选与父基线均由
> 评测端在公开验证集上独立测量，不采信提交方自报数字。

## A.1 复核方法

- **虚拟宿主**：向容器内 `python3 /app/harness.py train` 发送 `start` 帧，应答
  `history_request / model_request / state_request / candidate_request /
  artifact_read_request`，收 `round_complete`。
- **端口隔离**：`--network none`，挂载 `/data`（公开投影）、`/previous`（父产物）、
  `/state`、`/model`、可写 `/workspace`，与平台目录契约一致。
- **独立测量**：把候选文件挂到 `/model`，按 `predict_argv` 启动预测进程，
  **逐行写、逐行读**（协议要求写 flush 后才能读下一行），用真实标签算分。
- **独立父基线**：用数据包自带 `baselines/predict.py` 在验证集上跑一遍，
  三方复现 `baseline-info.json`：A `0.7140`、B `681.1598`、C `52.8686`。
- **模型通道**：仅 PyTRiO（`https://pytrio.com`），
  `POST /api/openai/v1/chat/completions`，需同时带 `Authorization: Bearer` 与
  `X-API-Key`；请求强制 `trust_env=False` 绕过本地代理。

## A.2 发现的问题与根因

### A.2.1 思考模型的 token 预算被 reasoning 吃光（最关键）

`aide_search.inference_options` 的 fast_path 使用 `min(1024, rnd.max_output_tokens)`。
Qwen3.5/3.8 是思考模型，先输出 `reasoning` 再输出 `content`。用真实尺寸的诊断
prompt 实测 27B：

| max_tokens | 耗时 | completion | reasoning | content 字符 | JSON 可解析 |
| --- | --- | --- | --- | --- | --- |
| 1024 | 30 s | 1024 | 1024（耗尽） | 0 | 否 |
| 2048 | 48 s | 2048 | 1555 | 1212（截断） | 否 |
| 4096 | 91 s | 3656 | 2772 | 2561 | **是** |

预算不足不会报错，而是**静默退化为模板提案**——比直接失败更危险。

### A.2.2 prompt 体积失控放大思考长度

`build_prompt` 原先把完整 `report`、`public_projection`、全部 candidates 超参、
完整 `frozen_baseline` 指标一起塞入，实际约 5 KB。prompt 越大，reasoning 越长：
实测 5 KB prompt 单轮 90~396 s，2 KB prompt 只需 10~17 s。

### A.2.3 提交镜像缺少 `libgomp.so.1`

`python:3.12-slim-bookworm` 不自带 OpenMP 运行库，LightGBM 扩展在导入期
`dlopen` 它。缺库时抛的是 `OSError`，而代码写的是 `except ImportError`——接不住。
后果：B/C 的每个回归 trial 全部失败，最终 `RuntimeError: all sandbox trials failed`。

### A.2.4 开发期 live 结论的勘误

开发期的「live 模式」日志显示：选定 `Qwen/Qwen3.8-27B` 后连续出现
**8 次** `live model failed, using stub: The read operation timed out`，成功 **0 次**。
原因是 `_live_model()` 在 `except` 中静默 `return _stub_model(...)`。

因此开发期所谓「stub 与 live 结果一致」，实际是**两种模式跑的都是同一套 stub**。
这些历史数据一律不作为 v1 参考，v1 成绩以附录 A.4 的独立测量为准。

### A.2.5 27B 可用性波动（非永久不可用）

复核期间曾观察到 `/api/models` 返回 `sample_available: False`，调用报
`404 no available actor`；数小时后同一 key 恢复正常。评测端因此改为
**按 `sample_available` 过滤并记录模型目录**，不把一次不可用当作永久结论。

### A.2.6 A 组 Acetaldehyde 跨批次不可分（数据性质，非代码缺陷）

公开投影是纯 batch-1 → batch-2 迁移（训练 445 条全来自 batch 1，验证 1244 条
全来自 batch 2）。实测：

| 评测方式 | macro-F1 | Acetaldehyde F1 |
| --- | --- | --- |
| batch1 内部 5 折 CV | 0.9273 | 0.8254 |
| batch2 内部 5 折 CV | 0.8859 | 0.9333 |
| batch1 训练 → batch2 验证 | 0.62~0.75 | **0.00** |

两批次的 Acetaldehyde/Ethanol 判别方向夹角 **106°**（余弦 -0.28）；
把 batch1 学到的方向直接用于 batch2，AUC = **0.105**（劣于随机，近乎反向）。
覆盖 20+ 种归一化、秩变换、CORAL、伪标签自训练、逐类阈值校准，
Acetaldehyde 最高只到 `0.251` 且 macro-F1 崩至 `0.40`。

**结论**：A 组的 Acetaldehyde 在跨批次条件下无法复现可观分数；
官方基线本身在该类别上也是 0。v1 的 A 组成绩见 A.4。

## A.3 已实施的修复

### A.3.1 运行库（根治）

`Dockerfile` 在安装依赖前加入：

```dockerfile
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
```

`cep_model.py` 两处导入改为 `except (ImportError, OSError)`：
训练侧退化为无树专家组合；推理侧**不静默降级**，抛出带病因的错误
（`checkpoint contains a LightGBM expert but lightgbm cannot be imported ...`），
因为跳过树专家会算出与训练时不同的预测。

### A.3.2 思考预算（`aide_search.py`）

- fast_path 预算 `1024 → 4096`，deep_path 上限 `6144`（过高会诱发 runaway thinking）
- 重试时预算翻倍，不再重复同样大小
- **显式传 `enable_thinking=False`**：实测 `reasoning_tokens` 由 1944 降到 0，
  单次调用 65 s → 15 s

### A.3.3 prompt 瘦身（`aide_search.py`）

新增 `_slim_report` / `_slim_candidate` / `_slim_baseline`，并移除对规划无意义的
`public_projection`。prompt 由约 5 KB 降至约 2 KB。

### A.3.4 评测端自身缺陷

- `_artifact_read` 原先只查本轮候选，而提交端 `contest_submission.py:424` 会
  `restore_artifact` 取历史产物 → 回滚轮直接失败。改为查本轮 + 跨轮 store。
- 模型调用瞬时断连会毁掉整轮 → 改为重试 3 次（指数退避），仅 4xx 不重试。
- 新增逐次记录 `requested_max_tokens / reasoning_tokens / content_parsable_json`，
  报告新增「模型回执可用」硬性指标（可用率 < 50% 判不通过）。

### A.3.5 第二轮代码审查修复（特征视图与工况统计）

**① 跨视图迁移被误判（影响最大）**

`fit_feature_spec` 生成的 `derived_paths` 原为 `[["key","__derived__"],["index",i]]`，
A 组的 `sensor_group_log_rel` / `l2_norm` / `rel_norm` / `sensor_l2` 四个视图
**衍生列数都是 128、名字完全相同**。于是 `migrate()` 的
`if list(model.meta["paths"]) == target_paths: return model` 会把「换视图」
误判为「路径未变」，直接返回旧模型——**新视图的特征被旧视图的 `mean/scale`
标准化，且旧 `w1[128:]` 权重未归零**。

修复：`derived_paths` 的 key 改为 `"__derived__:" + profile`。验证：切换视图后
`migrate()` 返回新对象，派生列权重全零（`w1[128:]` 全 0）。

**② C 组工况簇统计只取最近单点**

原实现 `members = x[:, sensors][distance == distance.min()]` 命中的不是「属于该
簇的全部样本」，而是**距离中心最近的那 1 个点**；单点样本的 `std` 为 0
（回退为 1.0），`mean` 只是噪声读数，削弱了工况归一化的稳定性。

修复：改用 `km.labels_ == k` 取整簇；对退化簇（< 2 样本）按距离取最近
`max(2, n//50)` 个样本兜底。`diagnostics._channel_shift` 的同类写法一并修正为
「对所有行做最近中心分配」。

**③ 规划器 prompt 丢失原语语义**

`_slim_candidate` 压缩后只剩超参，没有 `profile` 与适用场景说明——小模型无法
判断 `group_dual` 才是应对批次漂移的关键，容易误选 `l2_domain`，或把
`group_dual` 的 `alpha` 从 0.8 调到接近 0（此时专家融合被旁路）。

修复：
- 保留 `profile` 字段；
- 新增 `_PRIMITIVE_NOTES`，为每个原语附一句适用场景；
- 新增 `_ALPHA_FLOOR`（`group_dual` 下限 0.5、`sensor_dual` 0.4、
  `class_rebalance` 0.2），`sanitize()` 钳制时不再允许把关键权重调到失效区间。

**④ 文档口径**

`README.md` 补充：数据集背景以各包根目录 `TASK.md` 为准；
`baselines/README.md` 是三个包共用的旧模板，其中「B 为三分类」已过时
（B 实为 RUL 回归）。

### A.3.6 SDK 升级 1.0.2 → 1.0.4（分块上传协议）

平台于封版后发布 SDK 1.0.4，`sdk_src/` 已整体替换并重建镜像（describe 报
`sdk_version: "1.0.4"`）。协议变化与适配：

- **候选/状态改为分块上传**（`artifact_upload_protocol: "chunked-v1"`）：
  `upload_begin → upload_chunk×N → upload_finish` 三个新 RPC 帧，
  `candidate_request`/`state_request` 只携带 `upload_id`，不再内联 base64 文件。
  单项上限由 64MiB 升至 512MiB，文件数仍为 64。
- start 帧的 `resource_limits` 必须声明 `artifact_upload_protocol`，
  否则 SDK 直接报 `CHUNKED_UPLOAD_UNSUPPORTED`。
- 新增 `RPC_OUTCOME_UNKNOWN`：RPC 被中断后本轮会话作废，SDK 不自动重试。
- 平台资源口径：CPU 2 核、内存 4GiB；公开验证集可用于测量/选择，不得并入梯度训练
  （提交代码原有行为已符合）。
- 评测端宿主已实现三个上传帧（含 offset 校验与 sha256 摘要核对），
  stub 端到端验证通过；官方离线测试 18/18 通过。

## A.4 修复后的实测结果

真实 PyTRiO 网关，完整公开验证集，候选与父基线均由评测端独立测量。

**Qwen3.5-4B（轻量档，含 SwanLab 实验记录）**

| 数据集 | 基线 | 最终 | 变化 | 完成轮次 |
| --- | ---: | ---: | --- | --- |
| A · macro_f1 | 0.7140 | **0.8876** | +24.3% | 10/10 |
| B · rmse | 681.1598 | **489.8938** | -28.1% | 10/10 |
| C · rmse | 52.8686 | **47.5687** | -10.0% | 10/10 |

- 30/30 轮全部完成，硬性指标全部通过；模型回执可用率 23/40（57%）。
- 实验记录同步至 SwanLab（project `rsi`，workspace `DeepslateBricks`），
  逐轮记录主指标 / 父指标 / 基线、各类 F1、耗时、模型调用数与 reasoning 消耗、
  以及每轮的假设与决策理由。追踪在**评测端（宿主侧）**完成，不进入提交镜像。

**Qwen3.8-27B（推理档）**

| 数据集 | 基线 | 最终 | 变化 | 完成轮次 |
| --- | ---: | ---: | --- | --- |
| A · macro_f1 | 0.7140 | **0.8853** | +24.0% | 10/10 |
| B · rmse | 681.1598 | **245.4943** | -64.0% | 10/10 |
| C · rmse | 52.8686 | **48.9215** | -7.5% | 10/10 |

- 27B 档 30/30 轮全部完成，硬性指标全部通过。
- 模型回执可用率由修复前的 `1/11 (9%)` 提升至 `7/13 (54%)`；不可用的由重试与
  确定性兜底接管，并逐次记录在案。
- 单轮耗时由 90~396 s 降至 6.5~200 s，不再逼近墙钟。
- 27B 档 A 组第 8~10 轮连续提升（0.8511 → 0.8689 → 0.8853）由真实模型驱动，
  假设带具体诊断数值，例如：
  > 「当前模型在 Acetaldehyde 类别上的严重欠拟合（F1=0.5605）是由特征空间中的
  > 通道偏移（channel_shift）引起的，通过调整正则化强度（l2）和 alpha 参数
  > 来平衡模型复杂度与特定类别的拟合能力…」

**SDK 1.0.4 上的最终确认（Qwen3.5-4B，分块上传协议，完整公开验证集）**

| 数据集 | 基线 | 最终 | 变化 | 改进轮次 | 完成轮次 |
| --- | ---: | ---: | --- | --- | --- |
| A · macro_f1 | 0.7140 | **0.8876** | +24.3% | 2 | 10/10 |
| B · rmse | 681.1598 | **352.9649** | -48.2% | 3 | 10/10 |
| C · rmse | 52.8686 | **46.8773** | -11.3% | 5 | 10/10 |

- 30/30 轮全部完成，硬性指标 8 项全部通过；模型回执可用率 25/41（61%）。
- 逐轮实验记录同步至 SwanLab（project `rsi` / workspace `DeepslateBricks`）。
- C 组在第 1/2/5/7/10 轮连续五次独立测量改进（48.27 → 46.88），
  显示工况簇统计修复后回归链路持续受益。

**结论**：两个档位均显著优于官方基线，30/30 轮全部完成且硬性指标全通过。
- A 组：27B 0.8853 / 4B 0.8876（接近，说明关键在能否选中 `group_dual` 原语）
- B 组：27B 245.49 明显优于 4B 489.89（回归任务更依赖模型质量）
- C 组：4B 47.57 与 27B 48.92 相当

按综合表现建议提交使用 **27B**；4B 可作为低成本备选（A/C 表现接近）。

## A.5 明确未修复的部分

- **A 组 Acetaldehyde 跨批次不可分**：属数据结构性质，代码无法修复（见 A.2.6）。
- 曾实验出一个 `sensor_l2` 原语可将 Acetaldehyde 提升至 0.25，但该收益依赖目标
  批次的统计量（transductive），单样本流式 `predict` 无法获得；端到端测试只得到
  `0.043`，已在合入候选前撤回。该原语实现保留在 `primitives.py` 中但**未加入候选列表**。

## A.6 验收方式

```bash
# 单元测试（21 项）
python3 .workspace/dev_tools/test_submission.py

# 独立评测（竞赛口径：A/B/C 各 10 轮）
export PYTRIO_API_KEY=trio_...
python3 .eval/eval.py

# 干净镜像验证（不借助评测端 libgomp 兜底）
python3 .eval/eval.py --no-libgomp-repair --image rsi-submission:2.0
```

产物：`.eval/runs/<时间戳>/{report.md, report.json, events.jsonl}`，
其中 `events.jsonl` 记录每一帧协议、每一次模型调用与每一次独立判定。

—— 复核与修复记录，追加于 2026-11-19。

## A.7 V2 优化（2026-11-28）：文献驱动的指标改进

背景：榜单成绩分布显示 A 组有 15 支队伍 Macro-F1 > 0.9（我们 0.8876）、
B 组有 10 支队伍 RMSE < 300（我们 352.96）、C 组前 3 名进入 40–45 区间
（我们 46.88）。本轮以文献检索 + 离线台架实证的方式优化方法本身。

### A.7.1 文献依据

- **分段线性 RUL 标签**（C-MAPSS 经典配方，cap≈125）：[Improved piecewise linear degradation model (IEEE)](https://ieeexplore.ieee.org/document/9874872)、[Change-point labeling & PwL review (MDPI)](https://www.mdpi.com/2076-3417/13/21/11893)、[PwL cap=125 (PLOS One)](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0347312)。
- **LightGBM/集成在 C-MAPSS 的竞争力**：[Stacking ensemble (arXiv)](https://arxiv.org/html/2608.27940v1)。
- **e-nose 批次漂移 = 域偏移**：[Drift compensation via DA-ELM (Zhang 2015)](https://research.polyu.edu.hk/en/publications/domain-adaptation-extreme-learning-machines-for-drift-compensatio)、[SMOTE 增广 + calibration transfer (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12845625)、[Knowledge distillation drift compensation (arXiv)](https://arxiv.org/html/2507.17071v1)。
- **XJTU-SY 轴承 RUL 特征工程**：[Multi-domain features + TCN (MDPI)](https://www.mdpi.com/2076-3417/14/6/2354)。

### A.7.2 修复的真实缺陷（三个，均由离线台架暴露）

1. **MLP `asym` 损失符号反了**（`cep_model.py` train_backbone）：`error<0`
   （低估）被当作高估惩罚，与 ridge/lgbm 残差专家（惩罚 `residual<0` 即
   高估）方向相反，也与 C 赛题「高估惩罚更大」相反。后果：C 组候选系统性
   高估（overestimation_rate≈0.55，NASA 分数虚大）。修复后 C 单轮 trial
   NASA 从 10.3M 降至 7.8M（基线 14.1M）。
2. **分类 e-process 与宏 F1 不对应**（`gatekeeper.py` v3 块级近似）：stub 实测
   整体宏 F1 0.714→0.821 的候选被 `e=0.945` 拦截——「样本块内宏 F1」的加权
   损失差与整体宏 F1 只是近似对应，块内类别构成会重加权。v4 改为**类级分解**
   （`diagnostics.class_losses`：L_c = 1−F1_c，均匀权重 w_c=1/K，严格对应
   1−macro_F1）。修复中连带发现并修掉调用点把块权重字典传给类级损失的键不匹配
   bug（全部 weight 落 0 → e 恒为 1）。
3. **门控误杀真实改进**：B 的失衡上限 `parent+0.15` 曾拒绝 RMSE −13.6 的候选
   （overestimation 0.51 > 0.38；B 官方不计该辅助指标）；C 的 anchor-replay
   1.5% 容差对 ≤150 棵截断协议下的重型树配方过严（stub 实测 6.9% 的真实
   RMSE 改进被拦）。分别放宽为 B: `parent+0.30`（cap 0.65）、C: 5% 容差；
   尾部红线（late/early ×1.25、NASA guard、沙盒 0.70 硬顶）全部保留。

### A.7.3 新原语与新旋钮（全部经离线网格验证）

| 改动 | 数据集 | 离线实证（从初始基线父代单轮） |
| --- | --- | --- |
| `group_triple`：三视图（+rel_norm）+ 少数类过采样 + prior_strength 可调 | A | 0.7716 → **0.8567**（lr=0.003；Acetaldehyde 0.07→0.92） |
| `sample_weight_power`：高 RUL 样本按 `rel^power` 加权（RMSE 大目标平方占主导） | B | 625.7 → **498.5**（power=1.0；wp>1.5 回落） |
| `bearing_gbm`：LightGBM 主导残差专家 | B | 582.8（作多样性备选） |
| `augment_gain_sigma`：逐传感器对数正态增益增广（e-nose 域泛化） | A | 单独启用无增益（保留为可调旋钮，默认 0） |
| `conservative_bias` 默认下调（asym 修复后不再需要双重压低） | C | 50.55 → 49.90（bias 0.03→0） |
| `regime_big/regime_xlarge` 默认 wp=0.5 | C | 50.55 → 49.38 |

**反直觉结论（重要）**：文献标准的分段常值 RUL 标签（piecewise-clip）在
本赛题的**全寿命验证集上实测有害**（B：noclip 625.7 < cap800 650.4 < cap150
731.3，单调；C：cap130 65.8 vs noclip 50.6）。原因：本验证集含真实 RUL 高达
2537 分钟/542 循环的全寿命快照，健康段条件均值并非低平台，强行截断制造系统
性低估。已实现 `target_transform: "clip"` 代码路径并验证正确性，但**原语已从
候选列表移除**；若未来评测协议改为截断序列（官方 C-MAPSS 测试式），可重新启用。

### A.7.4 离线台架

`.eval/lab_offline.py`：不经 LLM/RPC 直接复用生产 trial 管线（同一套
spec/migrate/target-space/CEPPool/诊断代码）在公开验证集上测量任意配方，
用于额度消耗前的原语实证。用法见文件头注释。

stub 端到端冒烟（无 LLM，模板提案）经上述修复后：A 0.7140→0.8070（1 轮）、
B 681.16→498.52（1 轮）、C 52.87→49.27（1 轮），与离线台架预测一致。

**A.7 全量实测（2026-11-28，Qwen3.5-4B，30 轮）**：A 0.8876→**0.8967**（+0.9 分，
第 3 轮到达），但 B 352.96→429.08、C 46.88→48.51 反而退步——`sample_weight_power`
默认值改变了演化盆地，LLM 在新盆地里 7-8 轮原地打转；且 A 出现 2 轮
PARTICIPANT_EXCEPTION（12288 token 重试超时拖垮整轮），「运行稳定性」未通过。
结论：单轮更优的默认配方 ≠ 多轮演化的更优盆地；随后 A.8 给两个数据集补回
无加权盆地并修复流稳定性。

## A.8 评分维度对齐（2026-11-28 第二轮）：逐轮测量流形状优化

`main.md:23` 的客观评分（平均性能提升 15、最差阶段与恢复速度 10、稳定性 5、
资源效率 5）以**逐轮测量流**为载体：明知劣于父代的候选在流里砸出的深谷、
以及整轮 PARTICIPANT_EXCEPTION，会同时砸掉平均提升/最差阶段/稳定性/恢复四项。
本轮改造（`contest_submission.py` / `aide_search.py` / `eval.py`）：

1. **hold 机制**：trials 全部失败/超时、或最优 trial 实测仍劣于父代（>0.5% 噪声带）
   时，不再提交劣化候选，而是提交**父产物逐字节副本**（`primitive_id=hold_parent`，
   change_summary 如实写明原因）。hold 轮实测≈父代、判定 kept_parent、父链不变，
   运行流无深谷；下一轮从最优状态继续，恢复成本为零。trials 全部失败也不再
   raise 整轮失败。stub 验证：hold 轮流形完全平稳（最差轮变化 0.0%）。
2. **降级 finish**：判定/收尾阶段意外异常时降级为最小 finish（selected=parent），
   不让整轮以 PARTICIPANT_EXCEPTION 告终；只有降级 finish 本身也失败才上抛。
3. **锚点短路（资源效率）**：宿主实测未优于父代时判定必为 ROLLBACK，
   跳过候选 OOF 锚点（3 折重训）；父锚点也只在首轮（冻结锚点初始化）或可能
   ACCEPT 时计算。
4. **重试阶梯**：planner 重试从「预算翻倍（思考）」改为三级——原预算 → 翻倍
   → **关闭思考直出**（预算被 reasoning 吃光时拿到空 content，与其再烧长思考
   不如直接要答案），并加 deadline 保护。
5. **提案补齐**：LLM 只回 1 条有效提案时不再整批丢弃，保留该提案并补足模板
   提案到 2-3 条。
6. **B/C 双盆地**：新增 `bearing_base`（B，无加权盆地，v1 演化 549→476→353
   的起点形态）与 `regime_base`（C，无加权无偏置，asym 修复后单轮 49.90），
   与加权盆地并存，由 trial 实测裁决；`bearing_inv` 保持 wp=1.0 默认。
7. **worst_group 进诊断**（`diagnostics._group_rmse` + `_slim_report`）：B/C
   按轴承/发动机分组 RMSE 找出最差组进 prompt——客观评分含「最差阶段」
   底线项，规划器应优先修补拖底口的组。
8. **eval.py 宿主父指标修复**：improved 轮的 `decision.parent_metrics` 旧实现
   写死为初始基线（v1/v2 报告的父指标列与判定基准全部错挂），改为本轮父代的
   宿主实测（累积缓存命中，首轮才回退基线）。
9. **客观评分维度参考表**：`eval.py` 新增 per-dataset 平均候选变化/最差轮变化/
   最差后恢复轮数/父链单调性/总耗时表 + 全程 tokens，使虚拟评测端可按 35 分
   客观分的口径自检运行流形状。


**A.8 全量实测（2026-11-28 第二轮，Qwen3.5-4B，30 轮）**：流形达到目标——
30/30 完成、0 失败、最差轮 -0.45%（A）/ -0.0%（B）/ -0.3%（C）、父链全部单调、
最差后恢复 0 轮（回滚即时）。最终 A **0.8916**（4 轮改进）、B **376.71**（3 轮
改进）、C 48.7103（1 轮改进）。与 v1 相比 A +0.4 分，B/C 仍差（-6.7%/-3.9%）。

遗留两项硬检查未通过，归因与对策：
- **模型回执可用 49%（23/47）**：按预算分层——无思考 4096 档 17/18（94%），
  思考类（6144/12288/16384）合计 6/28（21%）。根因：救援梯第 3 级只是
  `pop("enable_thinking")`，网关默认仍开思考，16384 档 1/7 可用。
- **资源效率**：6 次「三级救援」各烧 ~25k tokens + 200-400s，且大多仍失败。

## A.9 第三轮：救援梯修复 + 模板再定位（2026-11-28）

1. **救援梯第 3 级显式关思考**（`aide_search.attempt`）：`enable_thinking=False`
   必须显式传入（pop 掉等于网关默认开思考）；v3b 中 6 次三级救援的
   16384 档因此 1/7 可用。修复后第 3 级应达到无思考档 ~94% 的解析率。
2. **B 模板再定位**：离线细扫发现 `shrink_reg + wp=1.0`（huber/ridge/强收缩）
   单轮 RMSE 459.2，优于 `bearing_inv`（mse 变体）的 498.5；B 列表重排为
   [bearing_inv, bearing_base, shrink_reg, bearing_gbm, strong_reg]，三盆地并存。
3. **C 模板再定位**：细扫显示 wp∈{0.5,1.0,1.5}×asym_weight∈{1.5,2.0,2.5} 都在
   48.35-49.18 噪声带内；取 RMSE 最优组合 wp=1.0 + asym_weight=1.5 作
   `regime_big` 默认。C 的单轮上限就在 ~48.5，v1 的 46.88 是多轮续训复利的
   结果，依赖规划器连 ACCEPT。
4. 提案补齐修复：LLM 恰回 1 条有效提案时，补足项必须先 sanitize
   （fallback 是 hyperparams 形态，trial 读 params，混形态会让 trial 全挂）。

**A.9 全量实测（2026-11-28 第三轮，V4，Qwen3.5-4B，30 轮）——当前最优版本**：

| 数据集 | v1 参考 | V4 | 变化 | 改进轮 |
| --- | --- | --- | --- | --- |
| A | 0.8876 | **0.8963** | +0.9 分 | 2/10 |
| B | 352.96 | **265.42** | **-24.8%**（进入榜单 <300 区间） | 6/10 |
| C | 46.88 | 48.35 | +3.1% | 1/10 |

全部 8 项硬性检查通过；流形零深谷（最差轮 0.0/-0.0/-0.0）、父链单调、
tokens 221k（v3b 290k，-24%）、回执可用率 56%（修复前 49%）。

C 说明：9 个未改进轮全部为诚实 hold（trial 确实找不到优于 48.35 的配方，
无门控误杀）；r2 曾测得 48.3163 但 e=1.001 < 1.01 被噪声过滤拦下，属设计行为。
v1 的 46.88 是旧 asym bug（推向高估）+ 多轮续训复利 + 幸运探索路径的产物，
在修复后的语义下单轮上限约 48.3；若未来要追 C，方向是给 C 增加新的
特征视图/模型族，而不是调门控。


## A.10 漂移流适配（2026-11-29）：客观评分规则驱动的机制补强

组委会公开客观评分细则后确认：正式评测是**带预设漂移事件的漂移流**——阶段为评测前
冻结的数据划分，每阶段结束时测当时选中的模型；负 G 参与综合性能平均；稳定性按
「旧阶段样本上 最终模型/当时模型」的保持率计分（≥0.95 满分）；恢复速度以漂移前
一阶段为基准（×0.90/÷0.90 容差）。三项引擎补强（`contest_submission.py`）：

1. **跨阶段回放缓冲（抗遗忘）**：每轮训练行并入常驻回放库（按 id 去重、水库算法 R
   均匀覆盖整条流，容量 15000 行）；之后每轮以「当前 + 回放（≤30% 当前行数）」的并集
   训练。静态数据下去重后回放零激活，训练集与 V4 逐位一致——试运行行为不变。
2. **漂移检测与探索记忆重置**：按投影指纹（分组集合 + 特征一阶矩）跨轮对比，分组
   Jaccard<0.7 或特征均值漂移 >2σ 判定切换；触发后清空 tried_signatures/cooldown/
   rollback_streak（预漂移分布下的探索记忆失效），本轮 trial 预算 0.72→0.80。
   静态数据绝不误触发。父锚点缓存键加入分组集合哈希，漂移后自动失效。
3. **锚点协议修复**：`_oof_anchor` 此前不透传 `sample_weight_power`，wp0/wp1 候选
   的锚点完全相同；现已随预算透传。

**模拟漂移流验证**（C 组按 FD001→002→003→004 四阶段，每阶段 12000 行，配方同生产）：
漂移检测逐段正确触发；新阶段适应代价 1-2%（43.9→44.2 / 55.9→56.6 / 57.8→58.1）；
旧阶段保持率均值 **0.938 → 0.954**（0.95 及格线），达标批次 33%→67%，按规则口径
该包稳定性分 4.90 → 4.97。静态 stub 回归逐位一致（B 498.52/455.21/451.78）。

**正式评测的 Sampler 决策依据**（1128 vs 1129 试运行 A/B 对比）：基础 Sampler 隐藏
成绩全面占优（A F1 +0.65pp、B MAE 好 39%、B RMSE 好 3.9%）；A 组公开 F1 四轮全部
饱和于 0.981–0.984（基础/微调皆然），公开分数无区分度，正式评测选用基础 Sampler。

**A.11 四轮试运行汇总（1122 / 1128 / 1128-FT / 1130）**：完整对照表见 `作品文档.md`
§3.5。要点：A 组公开饱和（0.981-0.984）、隐藏随运行波动（0.9088-0.9162，1128 最高）；
B 组隐藏 RMSE 为唯一结构性退步点（v1 wp=0 配方 463.7 vs V4/V5 加权默认 565-587，
公开反向不迁移）；C 组公开→隐藏稳定退化 ~5 循环，1130 的 NASA 36.67e9 为四轮最好；
1130 token 332,958 为四轮最低。cf3ec10b（11.29）因网关 RPC_OUTCOME_UNKNOWN 在 B r7
被平台保护性中止，原镜像重提交即 1130 完整运行（三包 10/10 零失败）——引擎的重试梯/
模板兜底/降级 finish 防线在平台环境得到检验。

## A.12 正式提交双版本打包（2026-11-30）

正式评测最多 2 次、取较高成绩。规程公布后确认：客观分只看主指标（A Macro-F1、
B RMSE、C RMSE），B 的 MAE / C 的 NASA 不计分——此前「B MAE 不得劣于 1128」的
约束在评分口径下是空的，B 组配方选择因此解开。

| 提交 | 镜像 tar | 对应提交 | B 组默认 | 押注 |
| --- | --- | --- | --- | --- |
| 提交 1 | `rsi-submission-5.0-submit1.tar` | 本提交（A.12） | **wp=0** | B 隐藏 RMSE（唯一有正面证据方向：1122 的 463.7） |
| 提交 2 | `rsi-submission-4.0.tar` | `5abd03b` | wp=1 | A 隐藏 F1（V4 历史最高 0.9162）+ C 稳定 |

两次都用基础 Sampler（微调版隐藏全面更差：A −0.65pp、B MAE +39%，已排除）。

提交 1 改动：`bearing_inv` / `shrink_reg` 的 `sample_weight_power` 1.0→0.0，
其余与 V5 完全一致（A/C 逐位不变，漂移流适配全部保留）。离线复验
`shrink_reg`(wp=0) 公开 RMSE=549.9208，与 1122 试运行第 1 轮 549.9208 逐位一致。
单测 25/25；镜像 describe / libgomp / uid 65534 / 初始基线 predict 冒烟均通过。

不选 v1 镜像作提交 1 的原因：v1 缺 hold / 回放 / 漂移检测，新规则下的恢复速度、
稳定性与最差阶段三项会吃亏；把它的 B 配方搬进 V5 才是正确做法。

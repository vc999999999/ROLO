# SkillFlux Agent 实现计划

版本 v0.4 · 2026-12-15 · 待实现 · [需求设计与验收标准](requirements.md)

> v0.4 变更：对齐 SkillFlux 路线 B。新增 **M-1 · P0 小试**；新增 `replay`（无原 Skill 重放复核）与 `export-public`（SkillFlux 公开候选包）子命令；`calibrate` 固定在无原 Skill 条件下运行，`check-lift` 按分组分配保留全部尝试；M5 改为 U0/U1/D0/D1 四格加无 Skill 教师归因组 N，以 `D0 − U0` 作为扩产关口；路由、`+reasoning` 与脚本型 Skill 家族降为内部对照，偏好分叉与 RLVR 保持在 M6；验收清单扩充为 T01–T31。

> v0.3 变更（保留）：放弃首版“从零自研 64 MiB Go 执行内核”和“单命令内瞬时文件内核拦截（旧 T05）”，改用**部署一致的真实 Harness + 宿主机薄采集代理 + 步级容器快照**；容器与评分镜像显式锁定 **LibreOffice headless** 真实公式求值引擎；将评分门禁升级为“多形态参考解防误杀 + 变异反例防误通过”的双向门禁，并解耦 Tier 1 离线确定性评分与 Tier 2 回复审计缓存；新增 `check-lift`（Skill Lift 门禁）、`avg@k` 难度分档、按 Skill 类型分流视图、严格前缀单调切段、助手动作侧去重与多轮 `<think>` 模板校验；**将训练收益对照前移至 M5（批量调度 M6 之前）作为扩产硬关口**；验收清单重构为 T01–T26。

**最终验收在一台干净机器上进行。** 接收方仅凭有版本的数据包，就能离线校验文件与签名、还原每轮物理可见输入、恢复步级工作区、在无模型依赖下复算 Tier 1 产物断言、加载并验证训练样本掩码，并审阅具备统计检验力的训练收益对照报告。

## 1. 技术决策与验证基线

| 决策 | 首版做法 | 选择依据 |
| --- | --- | --- |
| 执行与采集架构 | **宿主机薄 HTTP 采集代理 + 与部署一致的真实 Harness（首版默认 Pi + 只读事件/工具扩展）+ 隔离容器沙盒**，保留 Harness 无关的标准事件契约 | [选型实测](../research/history/rollout-source-evaluation.md) 验证了本地回环中的请求核对及工具截断前输出采集。完整重试对账、容器隔离和部署协议一致性在 M1 验收。后续仅在实测采集宿主成为瓶颈时再独立评估重写调度层 |
| 推理与教师池 | 统一兼容工具调用、流式响应与公开推理字段的 HTTP 适配层。训练视图主力采用**条款明确允许训练的开源权重教师模型**（合规托管或自部署 vLLM/SGLang）；闭源受限 API 仅用于审计/评测对照 | 严格满足 R1/T23 条款合规；自部署推理端还可一并采集采样 `token_ids` 与 `logprobs`，平滑衔接后续在线 RLVR 与策略蒸馏 |
| 工具与沙盒 | 正式工具表（读、写、编辑、搜索/列目录、无状态沙盒命令行、以及与部署一致的 `Skill` 加载接口）由“目标部署配置”统一声明，消除任务清单与运行时不一致。表格容器预装并锁定 `python3`、`openpyxl` 与 **LibreOffice headless** | 保证训练接口与学生部署完全一致；无状态 `bash`（`TMPDIR` 位于可写层内）配合步级可写层快照使 `branch` 真正可恢复；`openpyxl` 自身不求值，必须锁定真实表格引擎才能完成 M2 的重算与扰动校验 |
| 任务供给 | **Skill 逆向模板合成（LLM 提议 + 人工审定 + 双向评分门禁）** + 结构/语义变体生成器 + Skill Lift 门禁 + 学生 `avg@k` 校准 | 2 个简单模板扫行数只会产出脚本 95% 雷同的伪多样性；以 Skill 能力点逆向构建 ≥12 个异构训练模板 + ≥5 个留出模板 + 近邻负对照，才能兼顾数据杠杆与对照实验检验力 |
| 两层验证 | Tier 1 独立容器离线确定性评分（LibreOffice 重算 + 扰动 + 多断言）；Tier 2 终轮回复事实矛盾审计（版本化缓存进证据，与 Tier 1 离线复判解耦） | 解决“自然语言回复核对”与“离线无模型确定性复判”的架构矛盾，同时保护终轮停止（EOS）监督不被无害总结误杀 |
| 训练对照（前移至 M5） | 离线小规模微调（建议 Qwen3-4B + LoRA，固定 token 预算，≥3 随机种子），**在 M6 重型批量底座之前执行**；主对照为 U0/U1/D0/D1 四格，首要指标 `D0 − U0` | 先证伪“去 Skill 后学生仍变强”这一产品命题，避免在数据策略尚未验证前过度投资高并发底座 |
| 去依赖复核 | 静态扫描 + 学生工具表重建 + 全新无原 Skill 容器重放（`replay`），反馈改变时从变化处重新采样 | 静态扫描无法证明动作在无 Skill 环境中仍成立；复用 M1 的初始树与步级快照，增量开发量有限 |
| 公开交接 | `export-public` 按 SkillFlux 产品需求 §5–§6 产出 `candidate` 公开包；审核、正式签名与发布由 SkillFlux 下游完成 | 让公开包格式有明确负责方，并保证只从私有证据白名单派生 |
| 存储与归档 | 原始事件追加写，大对象按 SHA-256 内容寻址落盘；M6 接入 SQLite 计划/租约台账与可插拔签名归档器（评估 TrajSeal 适配性） | 支持内容去重、离线搬运与崩溃恢复；不把签名有效等同于源事件完整，源端自增序号对账单独校验 |

### 已有依据与改造起点

前期调研与现有仓库提供了可直接复用的验证基线和需要立即修正的缺口：

- **已验证的采集范围**见[适配器对照实验](../research/history/rollout-source-evaluation.md)与 [Pi 直连记录](../research/history/pi-direct.json)。Pi 1.6.1 直连的 3 个脚本用例共发出 8 次请求，发送载荷与回环端收到的 JSON 逐字段一致。工具合并输出为 184,379 字节，模型可见文本为 51,367 至 51,373 字节。带 Skill 的用例在第 2、3 次请求中包含正文。该实验未分离 stdout 与 stderr，也未使用真实模型或容器。
- **现有基准代码与缺陷已定位**：
  - [tasks.ts](https://github.com/vc999999999/Skillflux_Cloudflare/blob/4996f9296a4fb48323a27425eaaf77b375278b18/bench/src/tasks.ts) 的任务哈希逻辑覆盖共享评分依赖，可升级为模板版本、变体参数、Skill 类型与锁镜像 digest 的联合寻址。
  - [run.ts](https://github.com/vc999999999/Skillflux_Cloudflare/blob/4996f9296a4fb48323a27425eaaf77b375278b18/bench/src/runner/run.ts) 与 [run-grader.ts](https://github.com/vc999999999/Skillflux_Cloudflare/blob/4996f9296a4fb48323a27425eaaf77b375278b18/bench/src/grade/run-grader.ts) 提供独立工作区与超时子进程评分参考，需补齐宿主机物理代理、步级快照与 `ungraded` 故障隔离。
  - [file_inspect.py](https://github.com/vc999999999/Skillflux_Cloudflare/blob/4996f9296a4fb48323a27425eaaf77b375278b18/bench/tasks/_lib/file_inspect.py) 仅读取 `openpyxl(data_only=False)` 静态公式字符串，无法重算公式；[budget-total-formula/grade.mjs](https://github.com/vc999999999/Skillflux_Cloudflare/blob/4996f9296a4fb48323a27425eaaf77b375278b18/bench/tasks/anthropics-skills-xlsx/budget-total-formula/grade.mjs) 硬编码类别常量且漏检 `1801` 与 `SUM(B2:B8)`；[unrelated-poem/grade.mjs](https://github.com/vc999999999/Skillflux_Cloudflare/blob/4996f9296a4fb48323a27425eaaf77b375278b18/bench/tasks/anthropics-skills-xlsx/unrelated-poem/grade.mjs) 仅检查 `>= 4 行非空`，均须在 M2 重写并通过双向门禁。
  - 现有 [budget-total-formula/task.json](https://github.com/vc999999999/Skillflux_Cloudflare/blob/4996f9296a4fb48323a27425eaaf77b375278b18/bench/tasks/anthropics-skills-xlsx/budget-total-formula/task.json) 声明 7 个工具（含 `Glob`、`Grep`、`Skill`），须与目标部署配置统一，避免运行时与任务定义打架。

## 2. 数据包结构与接口

下列接口为开发提案，采用统一 CLI（如 `sf-data`），将采集代理、沙盒运行、评分、任务供给、导出与校验解耦为清晰子命令：

| 操作 | 输入 | 输出与约束 |
| --- | --- | --- |
| `synthesize` | Skill 目录/文档、任务族目标 | 解析 Skill 能力点、脚本与故障模式，辅助生成候选模板草案、多形态参考解与变异反例配置（标记 `skill_derived`，须人工审定并过双向门禁后入库） |
| `generate` | 审定模板、结构/语义参数空间、种子 | 确定性产出变体及输入哈希，逐变体执行 M2 双向评分门禁（多参考解全 pass + 变异反例全 fail），不合格变体不得派发 |
| `check-lift` | 模板试点切片、Skill 修订、教师模型、部署配置、预登记主指标与最低有意义差异 | 在相同输入与工具下配对运行 `with Skill` 与 `without Skill`，主比较按 `arm` 保留全部尝试，`usage` 另报；输出 Skill Lift 报告并写入 `quality/skill_lift.jsonl`；无正向提升则拦截进入 Skill 驱动生产 |
| `calibrate` | 通过门禁与 Lift 的变体集、逐变体教师试跑记录、学生模型、k（默认 4）、部署配置 | 学生在**不加载原 Skill**、仅有通用工具的配置下试跑 k 次，计算 `avg@k`（`c/k`）与 `pass@k`，标注 `sft_learnable` / `rlvr_learnable` / `mastered` / `needs_review`。消耗计入批次成本 |
| `run` | 任务清单、教师模型池、目标部署配置、预算、私有存储路径 | 先登记计划，经宿主机薄代理与隔离容器执行并落盘原始证据、步级快照与标准轨迹 |
| `resume` | 批次 ID、持久化台账 | 恢复未完成计划；需重跑的任务创建新 `trace_id`，已封口任务不重复计费 |
| `branch` | 已封口轨迹、分叉步 k、目标模型（须同源）、重采样次数 | 将父 `request_id` 绑定到请求发出前的快照。恢复第 k 步结束状态时，重采其后的下一次模型请求，沿用原请求前缀，产生带 `branch_of` 与 `branch_step` 的新尝试 |
| `regrade` | 已封口输入与产物、Tier 1 评分器与锁定镜像版本 | 在独立隔离环境离线复算 Tier 1 断言，追加新版本结果，历史证据保持只读 |
| `replay` | 已封口轨迹、去 Skill 转换结果、学生工具表、归一化规则版本 | 从冻结输入与初始树启动全新无原 Skill 容器，按序重放拟保留的工具动作，逐步比对学生可见反馈并复算 Tier 1；写出 `replay_status`（`passed / diverged_resampled / rejected / not_run`）与偏差原因。反馈实质改变时可按配置从变化处以同一教师、无 Skill 条件重新采样，生成带 `resampled_from` 的新尝试 |
| `export` | 批次、用途、训练视图、分词器与模板配置、目标版本 | 校验权限、四项授权、分区、前缀单调性、逐动作准入、动作侧去重与多轮模板掩码；`skill_distilled` 另须 `replay_status` 通过。写出实际样本与来源映射，封口签名且禁止覆盖旧版 |
| `export-public` | 已导出的 `skill_distilled` 训练视图、公开白名单、学生配置（profile）、公开自测任务 | 按 SkillFlux 产品需求 §5–§6 写出 `data_mode=candidate` 公开包（`data/`、`labels/supervision.jsonl`、`profiles/`、`scripts/`、`evaluation/`、`evidence/`、`reports/`、`manifest.json`）。执行敏感信息与工作簿隐藏页/元数据扫描，缺 `training` 或 `redistribution` 许可即拒发；公开 ID 不暴露私有路径，私有侧保留反查映射 |
| `verify` | 数据包、可信公钥、校验模式 | 离线检查清单、哈希、源序对账、步级恢复、Tier 1 复判、前缀单调性与掩码；任一必需项失败返回非零状态 |

包内全部路径相对包根目录解析，离线验收无需生产数据库或在线模型访问：

```text
<dataset_id>/<version>/
├── manifest.json                   批次配置、格式版本、文件清单与 SHA-256
├── manifest.sig                    清单分离签名与签名密钥标识
├── templates/<template_id>/        模板定义、结构参数空间、多参考解、变异生成器与双向门禁报告
├── tasks.jsonl                     变体原文、输入哈希、来源、分区、成功条件、Skill Lift 与 avg@k 分档
├── environments.jsonl              镜像 digest（含 LibreOffice）、Harness/代理版本、目标部署配置与复建步骤
├── models.jsonl                    教师与学生模型版本、采样配置、服务商条款与训练许可
├── skills.jsonl                    Skill 类型（knowledge_sop/script_augmented）、修订、快照与授权
├── jobs.jsonl                      计划项、派发结果与未启动原因
├── traces.jsonl                    每次尝试的执行状态、用量、Tier 1/2 判定、覆盖级别与分叉关系
├── evidence/
│   ├── blobs/sha256/<digest>       去重存储的原始请求、响应、工具输出、步级快照文件与二进制产物
│   ├── graders/<grader_id>/        版本化 Tier 1 判分程序、依赖锁、多参考解、变异反例与复判输入
│   └── runs/<trace_id>/
│       ├── events.jsonl            按采集顺序保存的原生事件及源端序号
│       ├── requests.jsonl          每次物理请求、流式分片、公开推理及可选 token_ids/logprobs 引用
│       ├── tools.jsonl             工具原始参数、三层输出引用、截断规则与送达证据
│       ├── workspace.jsonl         初始树、每步工具前后可写层快照（workDir/$HOME/$TMPDIR）、最终产物与瞬时边界说明
│       ├── verification.json       Tier 1 确定性逐项断言、重算/扰动结果与失败依据
│       ├── reply_audit.json        Tier 2 终轮回复事实矛盾审计缓存（检查器版本、声明比对、矛盾标记）
│       ├── replay.jsonl            无原 Skill 重放复核：移除清单、重建工具表、逐步反馈比对、replay_status 与复判引用
│       └── seal.json               源事件对账、缺口、完整性与封口状态
├── trajectories/<trace_id>.jsonl   规范化轨迹，逐项回指原始证据
├── training/<profile>/
│   ├── profile.json                视图类型、Skill 策略、分词器与模板哈希、长度、思考模式与掩码规则
│   ├── sft.jsonl                   可加载的有序上下文、工具与 target_message_indices
│   ├── labels.jsonl                样本 ID、token ID、监督区间与多轮模板掩码校验结果
│   └── lineage.jsonl               样本到任务、运行、请求、切段点、动作与视图变换的映射
├── rlvr/<env_export>/              可选：符合 Harbor/OpenEnv 单阶段约定的可验证奖励任务包导出
├── quality/
│   ├── skill_lift.jsonl            各模板带/不带 Skill 试点对照与 Lift 门禁结论
│   ├── difficulty.jsonl            每个变体的学生 c/k、avg@k、pass@k、教师通过率与分档
│   ├── actions.jsonl               逐动作分类、规则版本与判定依据
│   ├── dedup.json                  输入侧与助手动作/代码侧双维度去重统计与聚类截断记录
│   ├── decisions.jsonl             各用途 eligibility（accepted/rejected/review）与理由
│   ├── exclusions.jsonl            不完整记录、异常、条款拦截与分区冲突
│   └── metrics.json                质量、训练价值、终轮停止占比、成本与各阶段耗时占比
├── experiments/<exp_id>/           M5 预登记方案、U0/U1/D0/D1 与组 N/B/C/E 结果、多随机种子、按模板配对置信区间与扩产决策
├── public/<slug>/<version>/       export-public 产出的 SkillFlux 公开候选包（可独立搬运，不引用本包其他路径）
└── REPRODUCE.md                    环境恢复、Tier 1 离线复判、重导出与已知采集边界说明
```

**交付规则**

1. 每个内容引用包含 `sha256`、`bytes`、介质类型、保存状态及缺失原因。合格样本依赖的对象必须随包交付并可离线解析。
2. 环境清单锁定容器镜像 digest（含 Python、`openpyxl`、LibreOffice headless 等全部执行与评分依赖）、Harness 与代理版本、目标部署配置、时区、网络与挂载策略。明确声明外部推理服务不可冻结部分及单命令内瞬时文件不可观测边界。
3. `manifest.json` 覆盖除自身和 `manifest.sig` 外的全部文件；先封口再签名，禁止路径越界、符号链接逃逸与未登记文件。
4. 原始证据、评分材料与训练视图分权存放。无训练许可（含条款禁止或未知的教师输出）不得通过任何引用进入 `training/`。
5. Tier 1 离线复判严格零模型依赖；Tier 2 终轮审计缓存独立校验其版本与哈希，不阻断 Tier 1 离线重评。

### 标识与关键不变量

| 范围 | 主键与规则 |
| --- | --- |
| 模板与变体 | `template_id` 标识模板版本及来源（`human_authored` / `skill_derived`），`variant_id` 由模板版本、生成器版本、结构参数和种子确定。训练/留出分区以 `template_id` 为最小隔离单位 |
| Skill 与模型 | `skill_id` + 修订 + `skill_type`（`knowledge_sop` / `script_augmented`）+ 四项许可；每次尝试记录 `arm` 与 `usage`；模型记录请求名、实际版本、条款版本与 `training / redistribution / commercial / evaluation` 四项许可（未知即不允许） |
| 计划、重跑与分叉 | `batch_id` → `job_id` → 全局唯一 `trace_id`。重跑关联 `retry_of`；分叉关联 `branch_of`、`branch_step` 及同源模型标识（偏好对强制同模型）；重放后重新采样关联 `resampled_from` 与变化步 |
| 修复来源 | 预置错误在任务定义中登记 `seeded_errors[]`；动作级标注 `repair_kind = seeded / self / none`，仅 `self` 计入自主纠错与 20% 上限 |
| 请求与前缀切段 | `turn_id`、`request_id`、`attempt_id`、`call_id`、`parent_call_id`。连续轮次仅在 `system`、`tools` 完全一致且 `messages` 严格单调追加时合并为同一多目标样本，任何前缀突变（压缩/工具增删/历史改写）强制切段 |
| 源序对账 | 源端发前分配 `source_id` + `source_seq` 与应发清单，归档侧另记 `capture_seq`，杜绝用归档连续号掩盖漏采 |
| 样本去重身份 | `sample_id` 标识单段样本；同时计算 `input_hash`（输入/全对话去重）与 **`action_hash`（助手动作与生成代码规范化哈希）**，防止表面变体掩盖代码雷同 |

### 一条决策样本如何落盘（含严格前缀单调与多轮模板校验）

以下为 M0 格式校验夹具示例（单行写入 `sft.jsonl`，此处缩进便于阅读）。窄工具**仅用于 M0 格式回环测试**，正式样本必须带有目标部署配置声明的通用工具。

```json
{
  "sample_id": "fixture-csv-01-seg-0",
  "trace_id": "fixture-trace-csv-01",
  "task_id": "fixture-csv-count",
  "template_id": "fixture-csv",
  "split": "train",
  "view": "as_executed",
  "skill_type": "none",
  "fixture": true,
  "segment_index": 0,
  "prefix_monotonic_verified": true,
  "has_terminal_stop_supervised": true,
  "messages": [
    {"role": "system", "content": "只操作指定表格。"},
    {"role": "user", "content": "统计数据行数和 amount 列合计并保存。"},
    {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_table", "arguments": {}}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "amount\n120\n380\n500\n"},
    {"role": "assistant", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "save_result", "arguments": {"count": 3, "amount": 1000}}}]},
    {"role": "tool", "tool_call_id": "c2", "content": "{\"status\":\"ok\"}"},
    {"role": "assistant", "content": "已保存结果：共 3 行，amount 合计为 1000。"}
  ],
  "tools": [
    {"type": "function", "function": {"name": "read_table", "parameters": {"type": "object", "properties": {}, "additionalProperties": false}}},
    {"type": "function", "function": {"name": "save_result", "parameters": {"type": "object", "properties": {"count": {"type": "integer"}, "amount": {"type": "integer"}}, "required": ["count", "amount"], "additionalProperties": false}}}
  ],
  "target_message_indices": [2, 4, 6]
}
```

- 正式样本中，首次探查、有效执行、产物自检和无事实矛盾的终轮回复（索引 `6`）均进入 `target_message_indices`，保留完整停止分布；仅将确凿的冗余重复调用、报错调用、被覆写的错误写入或 Tier 2 检出矛盾幻觉的终轮回复移出监督索引。
- 导出 SkillFlux 公开包时，监督信息从样本中拆出，按 `sample_id` 一对一写入 `labels/supervision.jsonl`，字段为 `target_message_indices`、`target_call_ids`、`excluded_calls[{call_id, reason}]`、`terminal_supervised`；token 级区间只留在内部 `labels.jsonl`，由用户侧 `prepare.py` 按所选 profile 重新渲染生成。
- `labels.jsonl` 按目标分词器与固定模板（如 Qwen3 的 `qwen3_training.jinja`）实际渲染，记录 `input_ids`、左闭右开监督区间与解码一致性校验。`target_message_indices` 定位候选消息。对多调用消息，按 `attempt_id` 和 `call_id` 映射各自的 token 区间，只监督有效调用。共享片段无法归属时不计损失，无法可靠分离时屏蔽整条消息并记录原因。**针对 `+reasoning` 视图，必须在多轮（≥3 轮）工具调用夹具上实测历史 `<think>` 块在模板下的保留规则，确保所有 `target_message_indices` 对应的思考与动作区间均未被模板静默剥离或错位。**

### 四种训练视图的导出与拒绝规则

| 视图 | 适用前提 | 前缀构造 | 监督目标 | 拒绝条件 |
| --- | --- | --- | --- | --- |
| `as_executed`（路线 A，内部对照） | 全部 Skill 类型（含无 Skill） | 满足严格前缀单调一致的真实物理请求段 | 逐动作准入为“有效”的助手消息（含探索、执行、自检与无矛盾终轮回复） | 前缀非单调未切段、关键动作被截断、模板掩码失败、教师条款禁训 |
| `skill_distilled`（路线 B，首要） | **仅限通过 Skill Lift 门禁的 `knowledge_sop` 型 Skill，且 `usage` 证明正文实际进入请求**；`script_augmented` 型默认留在路线 A | 从真实请求中移除 Skill 描述、加载调用及结果与专用工具声明，按部署配置重建学生工具表，重新校验段内前缀连续性，再经 `replay` 复核 | 同上 | 目标动作引用 Skill 私有路径/脚本名或已移除工具；样本残留 Skill 原文片段；**文本中检出指向已删 Skill/指南的悬空指代**；`replay_status` 不是 `passed` 或已重新验收的 `diverged_resampled` |
| `skill_routing`（内部研究） | 候选列表中同时存在 **≥5 个候选 Skill（含干扰项）** | 做出是否调用 Skill 决策那一轮的真实物理请求 | 仅监督该决策轮次的动作（正向调用目标 Skill，或负对照跳过 Skill 直接执行任务） | 任务未通过；正向任务未调用或选错 Skill；近邻/远域负对照误调用 Skill |
| `+reasoning`（延后） | 叠加于上述任一视图 | 同对应基础视图，按多轮思考模板规则保留/对齐 `<think>` | 推理与动作一并计损失 | 任一目标动作缺少 `plaintext` 推理；多轮渲染时模板静默剥离了目标轮次的思考块 |

## 3. 分阶段实施（价值验证前置）

本计划打破“先造重型调度底座、最后才验数据效果”的传统顺序，先用 M-1 小试以最低成本跑通全链路并实测单价，再将**异构任务供给与真实训练对照提前至 M3–M5**；在留出集证实 `D0 − U0` 稳定为正之前，冻结 M6/M7 规模化底座投入。

### M-1 · P0 小试（单任务全链路）

对应 SkillFlux “P0 小试”。目标是用最少工程验证链路可走、教师与学生之间存在可用的难度窗口，并拿到正式试产的预算依据。允许使用简化实现（如 Pi + 简单转发代理 + 本地一次性容器），但输出字段须与 M0 契约草案一致。

1. 选定 1 个授权明确的知识型 Excel 公式检查/修复指南、1 个许可允许训练与再分发的教师、1 个学生基座修订；记录实际工具表、算力与预算。
2. 在 1 个修复类模板的 5~10 个真实变体上，配对跑教师有无 Skill，并让学生在无 Skill 条件下试做，估计教师–学生难度窗口。
3. 对通过的轨迹做去依赖与无 Skill 重放（可人工辅助），用少量合格样本跑一次 LoRA 微调、保存、新进程重载并跑公开自测。
4. 用 `export-public` 的草案格式产出一个 `candidate` 包，在另一台机器上仅凭该包完成准备、训练、重载与自测。

**完成条件**：一条真实样本的原始记录、独立复判、去 Skill 重放和训练标签能逐项对上；外部机器跑通重载与自测；产出教师/学生单次成本、`sft_learnable` 变体占比与正式试产预算估算。若难度窗口接近为空（学生已会或教师也做不对），先调整任务、教师或学生选择，再进入 M0。小试结果不对外宣称收益。

### M0 · 契约冻结、离线校验器与薄代理回环夹具

对应 R1、R4、R6。先定义冻结版数据结构与离线校验器，不从零写 Agent 循环。

- 冻结数据包目录结构、字段字典、枚举（执行状态、Tier 1/2 评分、覆盖级别、`skill_type`、动作四分类、视图类型）和各用途必填规则。
- 先实现 `verify` 离线校验器，覆盖文件哈希、源序缺口、工具配对、前缀单调切段、条款权限、分区隔离与模板掩码校验。
- 构造回环夹具（不耗真实模型额度）：测试正确运行、错误产物运行、源序缺口运行、文件篡改运行、以及多轮带 `<think>` 工具调用的模板渲染校验。

**完成条件**：干净目录可运行 `verify`，精准区分正常、错误、篡改、漏采、前缀非单调和模板剥离 `<think>` 错位六类用例；夹具样本标记 `fixture=true` 禁止混入正式训练集。

### M1 · 部署一致 Harness 采集与隔离容器沙盒

对应 R2、R3。在回环验证的基础上接入宿主机薄代理、目标部署 Harness（首版 Pi + 事件扩展）与容器沙盒，验证完整原始采集与步级回滚。

- **宿主机薄采集代理**：作为唯一模型出口转发 HTTP/SSE 请求，在物理层去除认证头后落盘原始请求体、流式分片、重组响应、公开推理（`plaintext/summary/encrypted/absent`）、可选 `token_ids`/`logprobs`、网络重试与用量。
- **目标部署配置与 Harness 扩展**：由批次配置统一注入系统提示、通用工具定义（读/写/编辑/搜索与列目录/无状态 `bash`/一致的 `Skill` 加载协议）和候选 Skill 列表；通过只读事件/工具扩展采集三层输出（`raw_output_ref` / `tool_result_ref` / `model_visible_output_ref`）与 Skill 读取轮次。
- **隔离容器沙盒与步级快照**：每次尝试启动干净无网络容器，挂载只读输入与受限可写层（`workDir`、`$HOME`、`$TMPDIR`），预装并锁定 `python3`、`openpyxl` 与 **LibreOffice headless**。每次工具调用前后记录可写层文件树快照与哈希，支持按第 k 步完整恢复以供 `branch` 使用；明确标出单命令内瞬时文件的不可观测边界，不造假中间字节。
- **污染与越权防线**：启动与读取时核验输入哈希，拒绝越界路径、符号链接换表与私有答案可见性；容器内无模型密钥与评分脚本。

**完成条件**：真实部署配置跑通带/不带 Skill 任务，全部物理请求与回环/代理捕获逐字节一致，长输出三层引用完整，离线从初始树和步级快照可无损复原最终产物及任意第 k 步工作区（含 `$TMPDIR`），切换两套目标部署配置时工具定义与提示同步变化。

### M2 · Tier 1 双向评分器门禁与 Tier 2 回复审计

对应 R4。先证明评分器既不放过错例、也不误杀合法多解，再允许进入任务工厂。

1. **构建 Tier 1 离线确定性评分容器**：固定输入副本与锁定镜像（含 LibreOffice headless），实现表格类统一验证原语——检查公式存在、LibreOffice 重算全表无 `#REF!/#DIV/0!/#VALUE!/#NAME?` 错误码、动态扰动原始输入单元格后重算核对目标公式数值按预期变化，并与冻结 CSV 逐行核对数值与格式。
2. **重写首批种子评分器**：按上述原语重写 [budget-total-formula](https://github.com/vc999999999/Skillflux_Cloudflare/blob/4996f9296a4fb48323a27425eaaf77b375278b18/bench/tasks/anthropics-skills-xlsx/budget-total-formula/grade.mjs)、[summary-sheet](https://github.com/vc999999999/Skillflux_Cloudflare/blob/4996f9296a4fb48323a27425eaaf77b375278b18/bench/tasks/anthropics-skills-xlsx/summary-sheet/grade.mjs)、[growth-column](https://github.com/vc999999999/Skillflux_Cloudflare/blob/4996f9296a4fb48323a27425eaaf77b375278b18/bench/tasks/anthropics-skills-xlsx/growth-column/grade.mjs)，并升级 [unrelated-poem](https://github.com/vc999999999/Skillflux_Cloudflare/blob/4996f9296a4fb48323a27425eaaf77b375278b18/bench/tasks/anthropics-skills-xlsx/unrelated-poem/grade.mjs)（杜绝 4 行任意文本混过）。
3. **实现双向门禁（防 FN + 防 FP）**：
   - 防误杀（FN）：每个模板至少提供 2 种不同合法实现（如 `openpyxl` vs `xlsxwriter`、不同合法公式表达如 `SUM` vs `SUBTOTAL`、不同合乎题意的行列排版），均须 `pass`。
   - 防误通过（FP）：自动变异生成器构造未处理原件、空文件、错单值（如 `1801`）、漏行、多行、公式少格（如 `SUM(B2:B8)`）、硬编码数值、删表等反例，均须 `fail`。旧版预算表评分器与硬编码期望评分器必须被门禁拦下。
4. **实现 Tier 2 终轮回复矛盾审计**：核对终轮回复中明确提及的文件名、关键数值、行数与格式声明是否与产物矛盾，结果带版本缓存写入 `reply_audit.json`；与 Tier 1 离线复判解耦。

**完成条件**：双向门禁拦下旧评分器及过严正则评分器；多形态标准解全通、变异反例全拒；LibreOffice 超时或崩溃进入 `ungraded`；Tier 2 能标出矛盾幻觉且不误杀无害总结语。

### M3 · Skill 任务工厂、Skill Lift 门禁与 `avg@k` 难度校准

对应 R1、R7。把“靠 Skill 产出多样高价值任务”做成核心生产引擎，为 M5 备齐具备统计检验力的任务基盘。

1. **双 Skill 家族与异构模板合成（`synthesize`）**：
   - 选定 **1 个授权明确的 `knowledge_sop` 型主 Skill**（路线 B 生产来源），另备 1 个 `script_augmented` 型对照 Skill（如 `anthropics-skills-xlsx`，仅作路线 A 与依赖检查，使用前核实许可）及 **4~6 个干扰 Skill 描述**。
   - 解析 Skill 文档、规范约束与典型错误模式，辅助生成并经人工审定沉淀训练模板、`validation` 与公开自测模板、独立留出模板（规模按 M-1 实测效应量做检验力核算，下限为 **≥12 个训练模板** 与 **≥5 个留出模板**；例如表格族涵盖坏公式修复、条件多表汇总 `SUMIFS/IFERROR`、带格式模板增量修改、脏数据清洗对账、多指标财务模型等）以及供内部路由研究的 **≥3 类负对照**。修复类模板须登记 `seeded_errors[]`。所有模板必须通过 M2 双向门禁。试跑前按模板和输入来源固定四类分区（`train / validation / public_eval / holdout`），覆盖正向任务和各类负对照。留出集的试跑结果只作记录，不参与选题或阈值调整。
2. **结构/语义变体生成（`generate`）**：参数空间聚焦会迫使模型改变代码或逻辑分支的维度（货币/千分位脏格式、空值与除零、重复键聚合、多表联动、编码异常、指令边界条件），每个模板产出 15~30 个通过双向门禁的变体。
3. **Skill Lift 门禁（`check-lift`）**：先登记主指标与最低有意义差异，用合规主力教师模型在各模板训练区试点切片上配对跑 `with Skill` 与 `without Skill`，主比较按 `arm` 保留全部尝试、`usage` 另报，将通过率、关键断言覆盖与步骤效率写入 `quality/skill_lift.jsonl`。无正向提升的组合移出 Skill 驱动生产并复查原因（Skill 质量不佳或任务过易）。分档前按预设的稳定通过标准核对每个训练变体的教师记录。试点未覆盖的变体在预算内补测，缺少证据时暂不分档。
4. **学生 `avg@k` 难度校准（`calibrate`）**：用目标学生基座（如 Qwen3-4B）在**不加载原 Skill** 的部署配置下为每个变体收集 `k=4` 次可评分结果。`ungraded` 单独记账，可评分结果不足时暂不分档。按 `avg@k = c/k` 分用途标记 `sft_learnable`（`avg@k < 0.5` 且教师稳过）、`rlvr_learnable`（`0 < avg@k <= 0.75`）、`mastered`（SFT 降权或剔除）与 `needs_review`（教师全败）。

**完成条件**：交付 1 个通过 Lift 的知识型主 Skill 与对照 Skill、满足检验力核算的训练/调参/公开自测/留出模板及 ≥3 类负对照（全部过双向门禁），完成 Skill Lift 报告与全量 `difficulty.jsonl`；留出模板仅校准、严禁产出训练样本。

### M4 · 去依赖重放、训练视图、逐动作准入与公开候选包

对应 R5、R9。实现高质量、无反向毒害、可交接 SkillFlux 的样本导出管线。

1. **严格前缀单调切段**：逐轮比对 `system`、`tools` 与 `messages` 前缀；发生压缩、动态工具变更或历史截断时自动切段，确保每个样本内每轮上下文逐字节忠于物理请求。
2. **修正版逐动作准入**：实现“默认保留有效链路、精准剔除坏动作”分类器（明确保留首次探查、中间生成脚本与产物后只读自检；屏蔽重复无变化只读、报错调用、被覆写坏写入与 Tier 2 矛盾终轮回复）；实现**模板级 P75 效率门槛**、**纠错轨迹占比上限（≤20%）**与**含终轮停止监督占比告警（<85% 告警）**。
3. **按 Skill 类型分流导出与去依赖重放**：
   - `knowledge_sop` 导出 `skill_distilled`（首要）：移除 Skill 描述、加载调用、结果与专用工具声明，按部署配置重建学生工具表，执行路径/脚本/原文片段扫描与悬空指代检测，再跑 `replay` 无原 Skill 重放；反馈实质改变时从变化处重新采样并重新验收，否则拒收；
   - `script_augmented` 默认只产出内部 `as_executed`（路线 A），不强行机械剥离；
   - `skill_routing`（内部）强制要求上下文存在 ≥5 个候选 Skill 并均衡正例、近邻负对照与远域负对照。
   - 动作级标注 `repair_kind`，预置错误修复不计入自主纠错占比。
4. **双维度去重与多轮模板校验**：同时计算输入侧与**助手动作/代码侧近重复率**，对代码高度雷同的聚类做上限截断；用目标分词器与模板（如 `qwen3_training.jinja`）实测渲染并校验掩码。`+reasoning` 的多轮 `<think>` 校验延后到 M6 之后。
5. **公开候选包（`export-public`）**：按 SkillFlux §5–§6 写出 `candidate` 包，生成 `labels/supervision.jsonl`、profile（含 `required_tools` 与工具协议）、`recipe.yaml`、三个脚本、公开自测与 `evidence/lineage.jsonl`；执行白名单与敏感信息扫描（含工作簿隐藏页与元数据）。

**完成条件**：人工构造的“含探查→写脚本→执行→自检→清理→正常回复”轨迹中自检与终轮回复均被正确保留，报错/重复读/矛盾终轮回复被精准屏蔽；去 Skill 样本在无原 Skill 容器中重放通过或被正确拒收/重采；脚本型 Skill 不再触发 T18 死锁；代码雷同变体被动作侧去重拦截；公开候选包在干净机器上可校验、准备、训练、重载并自测。

### M5 · 早期闭环试产与训练收益对照（扩产硬关口）

对应 R1 至 R9。**在投入 M6 重型批量底座之前，先跑出足够有统计检验力的第一批真实样本，回答核心命题：去掉原 Skill 后，用这批数据训练的学生是否显著变强？**

1. 使用条款合规的主力教师池，对训练模板的 `sft_learnable` 变体执行第一批受控采样（目标产出约 300~600 条跨模板去重合格样本，按用途分别计数），并在同一批任务上采集无 Skill 教师示范供组 N 使用。先分区再采样，严防模板跨集合。
2. 导出并重放复核 `skill_distilled`；同时保留内部消融用的“未经逐动作筛选的通过轨迹”与完整筛选的 `as_executed`。
3. **多随机种子训练收益对照**。实验前预登记主指标（`D0 − U0`）、最低有意义收益、退步限制、非劣界值、`ungraded` 处理、置信区间算法（按模板分组的配对重采样，95%）与决策规则。固定学生基座（如 Qwen3-4B + LoRA）、token 预算与超参数，至少跑 3 个随机种子：
   - **核心四格**：U0（未训练、无 Skill）、U1（未训练、加载 Skill）、D0（`skill_distilled` 训练后、无 Skill）、D1（训练后、加载 Skill）；
   - **组 N**：同任务、相近质量、相同 token 预算的无 Skill 教师示范训练，用于归因；
   - **内部消融**：组 B（未筛选通过轨迹）、组 C（完整筛选 `as_executed`）、组 E（多 Skill 候选与近邻负对照上的路由评测）。
4. 在独立留出模板上评测通过率、退步项、终轮停止正常率、超时与未评分比例，按模板等权汇总配对差值并报告每模板结果，完整写入 `experiments/<exp_id>/`。

**完成条件与扩产决策门禁**：
- 产出首批完整可验证真实数据包、公开候选包与对照报告。
- **扩产条件**为 `D0 − U0` 的区间下界高于预先登记门槛（至少高于零）且满足退步限制。任一条件未满足、证据不足或检验力不足时，冻结 M6/M7 扩建。
- 仅当 `D0` 显著优于组 N 时，才可宣称“由 Skill 生成的经验优于一般示范”；组 C 对组 B 的结果只用于判断逐动作筛选是否值得保留。点估计相同或差异不显著，均不足以单独证明非劣或归因。

### M6 · 批量调度、断点恢复、同模型偏好分叉、RLVR 导出与 `+reasoning`

对应 R1、R3、R5、R6。在 M5 证实数据配方有效后，再把执行管线升级为可长期无人值守的批量生产系统。多轮 `<think>` 模板校验与 `+reasoning` 视图导出亦在此阶段按需开启。

- **SQLite 计划台账与断点恢复**：先持久化计划、预算、教师分配与输入哈希，使用租约和尝试编号派发；请求前预留预算、响应后结算；支持进程中断后扫描未封口尝试、幂等重放与同 ID 异内容冲突拒绝。
- **限流、背压与容错**：仅对可重试网络错误有限退避；限制并发容器数、在途缓冲与打开文件数；慢盘或磁盘将满时触发背压并停止新派发，禁止静默丢弃原始证据。
- **批量同前缀同模型分叉（`branch`）**：在首次写入前、错误反馈后等关键决策点恢复步级容器快照，用**同一模型**（同教师或学生自身 on-policy）按逐字节一致前缀重采样，产出高纯度偏好学习（DPO/KTO）配对。
- **RLVR 环境包导出**：为 `rlvr_learnable` 变体导出可直接接入 Harbor/OpenEnv 单阶段训练器的任务包、锁定容器规格与 Tier 1 确定性奖励脚本。

**完成条件**：故障注入（断网、强杀、写满、重复提交）后计划总数与去向 100% 对账，重放零重复样本；分叉偏好对前缀逐字节一致且严格同模型同源；导出的 RLVR 环境包可在独立容器一键运行评测。

### M7 · 离线完整交付复现与规模化资源基线

对应 R6、§4。交付最终版本数据包并建立真实的产能与瓶颈基线。

1. 将完整数据包拷贝至一台干净、断网、无生产数据库、无模型密钥的验收机，执行 `verify` 验签、校验全部引用、恢复步级工作区、在独立容器复算全部 Tier 1 断言、并重导出训练视图核对样本与掩码哈希完全一致。
2. 按第 4 节执行长时间复用与多路并发基线测试，输出分项耗时拆解（推理等待 / 沙盒启动 / 工具执行 / LibreOffice 评分 / 任务供给 / 代理写盘）与整机资源曲线。
3. **性能优化决策**：仅当实测数据表明宿主机采集代理或 Harness 自身在目标并发下成为真实瓶颈（而非推理或沙盒）时，再独立立项评估替换为 Go 等轻量化调度/执行器。

## 4. 资源稳定性与瓶颈测量

首版不再把单一宿主机进程的绝对 RSS（如 64 MiB）设为前置硬门槛，而以**零静默丢证据、长时间无泄漏、慢盘背压有效、真实瓶颈量化**作为工程验收标准：

| 测试项 | 方法 | 核查重点 |
| --- | --- | --- |
| 长时间复用与内存稳定 | 同一代理进程连续运行 ≥10 批（混入超时、取消、坏输入与容器重启） | 代理进程 RSS 趋于平稳无持续增长泄漏，无孤儿容器、无未回收工作区，零串样 |
| 长表、大输出与流式分片 | 8 路并发处理 1,500+ 行表格与 180+ KiB 跨分片输出 | 流式重组结果及三层输出各自与对应原件哈希一致，工具只执行一次，大对象流式落盘不按批次总量堆积内存 |
| 慢盘与空间耗尽背压 | 限制磁盘写入速率并模拟磁盘写满 | 慢盘触发派发降速，写满后优雅停止新派发；受损运行严禁标为 `complete` |
| 并发扩展与真实瓶颈拆解 | 分别测 4、8、16 路并发（接入真实容器、LibreOffice 评分与真实/拟真推理延迟） | 同时计量代理进程、Harness、容器树与评分容器整机消耗；**分项报告推理、沙盒启动、工具执行、评分、写盘耗时占比**，以及每小时去重合格样本数与单样本真实总成本 |

## 5. 自动化验收清单（T01–T31）

每项自动化测试保留输入版本、配置、实际输出与判定依据；任一关键项失败均阻断该版本进入合格数据集。标注“（内部）”的项只阻断对应内部视图，标注“（M6）”的项在 M6 启用。

| 编号 | 注入或操作 | 必须满足 |
| --- | --- | --- |
| T01 | 正确工作簿、错金额（1801）、漏行公式（`SUM(B2:B8)`）、固定总额、无产物 | 仅正确工作簿 Tier 1 为 `pass`；错误产物即便回复完成也不得进入正例 |
| T02 | 工具输出 180 KiB，经截断与后续上下文压缩 | 三层输出引用均可恢复；训练前缀严格等于下一次物理请求；未送达结果有独立标记 |
| T03 | 交错工具调用、重复分片、参数未收全、取消、HTTP 503 | 按 `call_id` 准确配对，参数不完整禁止执行；网络重试、任务重跑与自主修复三者严格区分 |
| T04 | 源端声明 1 至 5，删第 3 条后连续归档；另将封口文件改 1 字节 | 前者报源序缺口，后者报 SHA-256 校验失败，两者均不得标为 `complete` |
| T05 | 跨 5 次工具调用依次创建、两次修改、重命名并删除同一文件；另在单次 bash 内创建并即刻删除临时文件 | 跨步变化在步级快照中完整可复原；单命令内瞬时文件按协议标明不可观测边界且保留完整命令输出，不伪造中间字节 |
| T06 | 注入邻居任务、旧产物、个人配置、私有答案、符号链接与读取前换表 | 未授权内容零进入物理请求；污染尝试立即终止并隔离，干净任务不受影响 |
| T07 | 执行强杀、磁盘写满、导入中断后重复提交同一批次 | 未封口尝试不变成成功；相同 ID 与内容幂等不重复写入；同 ID 异内容报错冲突 |
| T08 | 启动 4 次尝试：2 通过、1 失败、1 `ungraded`，仅 1 次产出合格示范 | 已评分通过率 = 2/3，示范产出率 = 1/4；重放统计不变 |
| T09 | 构造① mid-run 工具表/系统提示变化、② 右侧截断关键参数、③ 未来反馈混入、④ 多轮（≥3 轮）带 `<think>` 工具调用在目标模板下渲染 | ① 自动按严格前缀单调切段；②③ 拒绝该视图；④ 实测全部目标轮次 `<think>` 与工具调用均准确解码且掩码无偏移、无静默剥离 |
| T10 | 同模板变体跨训练/留出分区、换 ID 重复样本、授权未知 | 分区冲突拦截隔离；重复内容不重复计数；授权未知禁止进入 `training/` |
| T11 | 拷贝数据包至干净断网机器，移走生产库与模型密钥 | 验签通过，步级工作区与最终产物可还原，Tier 1 断言与固定配置训练样本 100% 离线复算一致（不依赖在线模型） |
| T12 | 执行第 4 节稳定性、慢盘/满盘背压与多路并发瓶颈测试 | 10 批连续复用无泄漏无孤儿容器，零静默丢证据，输出分项耗时占比与真实合格产量 |
| T13 | 首次写错→可见报错→主动修复，另设仅网络 503 自动重试对照，并测试纠错轨迹超过 20% 上限 | 修复轨迹仅对修正等有效动作计损失；网络重试不标自主纠错；超配额纠错轨迹按规则截断不超占比上限 |
| T14 | 在认证头、路径、输出与环境变量中埋入不同敏感哨兵标记 | 认证头与密钥哨兵零落盘；受限内容分权隔离，训练视图及可解析引用零泄露 |
| T15 | 用旧版预算表评分器、硬编码期望评分器，以及一个拒绝合法 `SUBTOTAL`/不同排版的过严正则评分器跑双向门禁 | 前两者因放过变异反例（FP）被拦；后者因误杀多形态合法参考解（FN）被拦；LibreOffice 扰动重算按预期生效 |
| T16 | ① 回环学生对变体 A `4/4` 通过、变体 B `1/4` 通过、变体 C `0/4` 通过，教师三者全通，变体 D 教师全败；② 另设无正向提升的零增益 Skill 切片 | A 判 `mastered`，B 判 `sft_learnable`+`rlvr_learnable`（`avg@4=0.25`，不因 `pass@4=1.0` 误判已会），C 判 `sft_learnable`，D 进 `needs_review`；零增益 Skill 被 `check-lift` 拦截 |
| T17 | 构造“首次读目录→写脚本→执行生成→产物只读自检→删中间脚本→正常回复”的优质轨迹，以及含重复无变化读、报错调用、被覆写坏写入、超模板 P75 步数门槛的轨迹。另测同一消息内一次成功调用和一次错误调用 | 优质轨迹中的探查、脚本、自检与终轮回复均判“有效”并保留监督。混合调用只监督可分离的有效调用，无法准确分离时整条消息不计损失。超门槛轨迹不进 SFT 但保留证据 |
| T18 | 分别测试 `script_augmented` 型 Skill（调用 Skill 脚本）与 `knowledge_sop` 型 Skill（含“如上文指南所示”悬空指代 vs 干净无指代）导出 `skill_distilled` | `script_augmented` 按策略默认跳过机械剥离而非误报故障；`knowledge_sop` 含悬空指代或文本残留被拒绝，干净样本零命中通过 |
| T19（内部） | 配置 ≥5 个候选 Skill（含同域干扰项），跑正向任务、近邻负对照（如 CSV 转 JSON 不建 xlsx）、远域负对照与误调用案例 | 正向与两类负对照均产出均衡 `skill_routing` 样本且仅监督判断轮；误调用与选错 Skill 均拒收并分别计入误调用率与选错率 |
| T20（M6） | 回环端返回明文、摘要、加密和无推理四类响应 | 四类如实标注；`+reasoning` 仅收全部目标轮次均为 `plaintext` 的样本，零事后补写 |
| T21 | 产物正确，分别测试① 终轮回复含无害总结语；② 终轮回复声称“已设置货币格式”而实际未设置；③ 批次终轮屏蔽超 15% | ① 保留终轮停止监督；② 仍为 Tier 1 `pass`，Tier 2 标出矛盾并屏蔽终轮回复；③ 触发停止完整性告警 |
| T22（M6） | 在第 k 步（此前向 `$TMPDIR` 写了中间文件）用同教师分叉重采样；另设跨教师（教师 A 与教师 B）配对及有外部副作用步骤的分叉 | 同教师分叉恢复完整可写层（含 `$TMPDIR`）且前缀逐字节一致；跨教师配对被偏好准入拒绝；外部副作用步拒绝分叉 |
| T23 | 教师条款为禁止训练、未知、开源允许训练各一 | 仅条款明确允许训练的开源教师输出进入 `training/`，其余保留在审计区并记录原因 |
| T24 | 切换两套目标部署配置（如 `Skill` 专用工具 vs `read_file` 协议），并在正式批次混入 M0 窄工具夹具 | 物理请求与训练样本严格对齐所选配置；含窄工具夹具的样本被拒绝 |
| T25 | 跑通 M5 对照流程。在其他条件通过时，分别构造 `D0 − U0` 区间下界高于门槛、点估计为正但区间跨零、教师 Lift 为正但学生无提升三种结果 | 报告含 U0/U1/D0/D1 与组 N 的按模板配对置信区间。只有第一种允许扩产，后两种均冻结；`D0` 未显著优于组 N 时报告不得宣称归因于 Skill |
| T26 | 同模板下两个不同 CSV 输入变体，但教师写出 95%+ 雷同的 `openpyxl` 脚本 | 输入侧去重未误删原始变体，**助手动作/代码侧去重**准确识别聚类并按上限截断导出，报告双维度近重复率 |
| T27 | 知识型 Skill 轨迹去依赖后：① 重放反馈一致；② 某步依赖 Skill 附带文件导致无 Skill 容器中报错；③ 仅时间戳与临时路径不同；④ 样本仍调用已移除的 `Skill` 工具 | ① `passed`；② 不拼接旧回答，重采后独立验收为 `diverged_resampled` 或 `rejected`；③ 按登记规则归一化后 `passed`；④ 拒收。未通过重放的样本零进入 B 包 |
| T28 | `check-lift` 中 `with` 组部分尝试未读取 Skill；另让学生校准误配为加载 Skill | Lift 主比较按 `arm` 保留全部尝试并另报 `usage`；未读取者不被静默移除。加载 Skill 的学生校准被拒绝分档 |
| T29 | 用 `export-public` 产出候选包，拷入无 ROLO、无原 Skill、无私有库的机器；另注入缺标签、重复 `sample_id`、预览重复计入训练、工作簿隐藏页含密钥哨兵 | 干净包可校验、准备、训练、重载并跑公开自测；各注入问题均被导出或校验拦截并指出具体文件或样本；字段符合 SkillFlux §5–§6 |
| T30 | 教师允许训练但禁止再分发、Skill 原文许可未知、四项全部明确允许各一 | 前两者可留内部审计或内部训练（按许可），但不进入公开候选包；只有第三者可公开导出 |
| T31 | 修复任务中教师① 修复预置错误；② 自己写错后看到报错并修复；③ 只发生网络重试 | ① `repair_kind=seeded`，计为修复示范；② `repair_kind=self`，计入自主纠错与 20% 上限；③ 仅记运维事件 |

## 6. 首次开发顺序

坚持 **“先证伪数据价值，再建规模化底座”** 的推进节奏：

0. **第零阶段（M-1）**：单个知识型 Excel 指南、单模板少量变体，跑通采集、去依赖重放、最小微调、重载与公开候选包外部复跑，实测教师–学生难度窗口与单价。窗口为空时先调整任务或模型选择。
1. **第一阶段（M0 + M1 + M2）**：用最小成本搭起“宿主机薄代理 + 目标 Harness + 含 LibreOffice 的容器沙盒 + Tier 1 双向评分门禁 + 离线校验器”。在种子表格任务上跑通端到端采集、步级恢复、双向门禁与离线复判。
2. **第二阶段（M3 + M4）**：集中攻克路线 B 的核心——以单个授权知识型 Skill 建设满足检验力核算的异构训练、调参、公开自测与独立留出模板，跑过 Skill Lift 门禁与无 Skill 学生 `avg@k` 校准，实现去依赖重放、精准剔错且保留自检的视图导出、模板掩码校验与公开候选包。
3. **第三阶段（M5，硬性关口）**：在动工 M6 之前，完成第一批真实样本试产与 U0/U1/D0/D1 + 组 N 的多随机种子 LoRA 对照。证实 `D0 − U0` 稳定为正后，再解锁 M6/M7 批量调度、同模型分叉偏好对、RLVR 导出、`+reasoning` 与按需性能优化。

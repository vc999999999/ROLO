# ROLO

ROLO 是本地小模型的工具轨迹与反事实屏蔽实验工具。它记录 Agent 每轮看到什么、调用了什么工具、收到什么回执，并支持从同一决策点遮掉一条回执重跑，检验答案到底依赖哪条信息。可以逐轮核对请求、文件变化和判分依据。

## 5 分钟跑通 demo

不需要 Docker、不需要下载模型权重、不需要 Node、不需要付费 API，全程离线。只需要 Python 3.12。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m rolo.demo        # 统一 CLI 就绪后也可用 rolo demo
```

demo 用确定性的 scripted 模型读两份内嵌的虚构文档，复用真实的会话核对（`rolo/checks.py`）和回执屏蔽对照逻辑（`rolo/retention/`），几秒内跑完两个任务。真实输出节选：

```text
== 任务 config-version ==
① 任务与轨迹摘要（source 原始运行）
  第1轮 可见回执: 无 | 动作: read(app.cfg)
  第2轮 可见回执: app.cfg(58 字符) | 动作: read(notes.txt)
  第3轮 可见回执: app.cfg(58 字符), notes.txt(58 字符) | 动作: answer: 3.7.2
② 硬判分（check_session 会话核对 + exact_answer）
  source  exact_answer: 通过 | 期望 '3.7.2' 实际 '3.7.2'
  drop    exact_answer: 失败 | 期望 '3.7.2' 实际 'unknown'
③ 回执屏蔽对照（第3轮分叉，目标 app.cfg 回执，对照 notes.txt 回执，净减少 61 token，长度差 0）
  条件      被遮回执          模型答案      exact_answer
  full      无                3.7.2         通过
  drop      app.cfg           unknown       失败
  control   notes.txt         3.7.2         通过
  outcome: only_target_drop_failed
  解释: 遮掉目标回执后模型答错，而遮掉等长的无关回执仍能答对：关键信息确实由目标回执携带，
  失败不能归因于输入变短或位置变化。
```

第二个任务 `license-check` 三种条件都通过（`passed_after_drop`）：答案在另一条仍可见的回执里，遮掉无关回执不影响结果。两个任务合起来说明屏蔽对照如何把失败归因到具体信息，而不是「输入变短了」。

三种条件的含义：`full` 保留完整历史；`drop` 只把目标工具回执的正文换成空串；`control` 改遮另一条净减少相同 token 数的无关回执。回执原文、调用编号、参数和文件都保留，模型可以重新调用工具。

`--out` 指定输出目录（默认 `artifacts/demo/run-*`，已被 Git 忽略），`--json` 输出机器可读报告。产物含 `demo_report.json`、逐轮索引 `turns.jsonl`、对照结果 `comparisons.jsonl` 和逐次请求的原始证据。demo 只演示流程和判分口径，不代表真实模型能力。

## 进阶文档

以下入口面向真实模型采集与复核，按需阅读：

- [产出样例](examples/README.md) · 不跑代码先看结果：14 条真实生成的工具轨迹（逐轮模型输入、工具回执、硬判分）和一次完整的 full/drop/control 屏蔽对照输出，全部原创虚构数据（CC0）。
- [工具回执保留实验](docs/retention.md) · 本地 MLX 模型从同一决策点重新执行，比较保留、遮目标和遮等长对照的结果，逐轮保存真实输入、显式推理和工具轨迹，可选保存原生 K/V。
- [本地运行](docs/p0.md) · 用模拟响应测试 P0 采集流程，或在 Apple Silicon Mac 上用 MLX 采集真实工作簿轨迹。
- [离线复核](docs/offline.md) · 凭签名批次和包外公钥检查证据、还原工作簿、复算得分。
- [有凭证的 Agent 记忆实验](docs/memory.md) · `rolo/memory/` 在独立会话中追踪记忆的写入、检索、引用、过期和撤销，比较三种记忆条件下的实际决定，支持离线重建 HTML 报告。
- [多 Skill 批量采集](docs/production.md) · 指定远程模型，从题库冻结小批次，完成采集、复跑和本地审核。

### retention 采集的近期新参数

- `--control-tolerance` · 等长对照允许的长度容差：整数（如 `8`，token 数）或 `[0, 1)` 的比例（如 `0.05`）。默认 `0` 只配对净长度完全相同的回执。配对方式记录在 `control_match`（`exact`/`tolerance`/`none`）和 `control_token_diff`。
- `--sweep` · 固定同一条回执，从首次送达到分叉轮逐轮重测，观察信息随时间的作用。
- `--max-tokens` · 单独调整每轮生成上限；`drop` 分支还统计 `target_resource_reaccessed`（语义上重读同一资源的次数）。
- K/V 快照按分支组整体预留预算（`--kv-mib`），避免只落盘半组对照；工具输出截断默认改为头尾保留（`head_tail`）。

### production 采集的近期新参数

- `--workers` / `--retry-failed` / `--continue-on-error` / `--transport-retries` · 并发采集（每个 worker 独立模型实例）、中断任务归档到 `_interrupted/` 后重试、耗尽重试后继续剩余任务、单请求瞬时网络错误重试。已完成任务的 `result.json` 直接复用，支持增量续跑。
- 导出侧 `--track all|clean|self_repaired` · 按自修复标注分流已审核样本；工作区快照按 SHA-256 去重，只增量保存新文件内容。
- `rolo.memory collect` 支持外部预登记题库（`--plan` + `--answer-key`）和远程教师（`--remote-url`/`--remote-model`/`--protocol` 等），不再局限内置场景。

## 可选重型流程

production 批量采集、release 导出和 SkillFlux / Hugging Face 双平台导出属于可选重型流程，新人默认不需要。它们需要 Docker、Node.js 22.19+、远程模型凭证，本地 MLX 模式另需约 4.61 GB 教师权重（`pip install -e ".[mlx]"`，仅 Apple Silicon）。测试套件使用本机模拟接口，不需要付费 API；完整测试命令：

```sh
.venv/bin/python -m unittest discover -s tests
```

## 采集结果

| 内容 | 可以核对的问题 |
| --- | --- |
| 原始证据 | 请求与响应是否完整，工具返回了什么，下一轮模型看到了哪些反馈 |
| 执行轨迹 | 每个动作对应哪次请求、哪个文件版本和哪条评分记录，失败和重试如何关联 |
| 质量报告 | 任务是否通过检查，移除指南后重放动作能否复现，操作过程是否符合题目要求 |
| 待审样本 | 哪些消息和调用符合筛选条件，对应哪些 token 和原始证据 |

判分与示范筛选分开记录。ROLO 不进行模型训练，也不评估训练收益。

## 项目结构

```text
rolo/demo.py          零依赖入门演示：scripted 模型 + 真实判分与屏蔽对照
rolo/                 采集、审计、重放、验签和查看工具，含 Pi 适配器
rolo/retention/       本地 Agent 分叉重跑、逐轮证据索引与可选 K/V 快照
rolo/memory/          跨会话记忆实验：预登记场景、三种记忆条件、离线报告重建
rolo/production/      多 Skill 批次、独立样例和双平台本地导出
config/               Python 依赖、模型版本与文件校验值
sandbox/              工具执行和工作簿评分使用的容器定义
skills/ledger-audit/  实验用工作簿修复指南
tests/                自动化测试，运行时在临时目录生成用例
docs/                 运行和离线复核说明
```

本地模型缓存在 `artifacts/models/`，demo 写入 `artifacts/demo/`，P0 实验写入 `artifacts/p0/`，多 Skill 批次写入 `artifacts/production/`。整个 `artifacts/` 已被 Git 忽略。原始采集包可能包含完整请求、命令、工作簿和输出，请单独保管。
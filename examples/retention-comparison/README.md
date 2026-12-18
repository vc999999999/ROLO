# 真实 full/drop/control 对比输出

本目录是 `python -m rolo.demo` 的一次真实运行结果（零 Docker / 零权重 / 零 Node / 零网络，确定性 scripted 模型 + 内嵌虚构文档），判分与屏蔽对照全部走真实代码路径（`rolo/checks.py` 的会话核对 + `rolo/retention/` 的分叉重跑）。

- `output.txt` · `python -m rolo.demo` 的完整终端输出（逐轮轨迹、硬判分、屏蔽对照表）。
- `result.json` · `python -m rolo.demo --json` 的完整机器可读报告（与产物里的 `demo_report.json` 相同）。

## 三种条件的语义

从同一决策点分叉重跑，唯一允许的改动是把一条工具回执的正文换成空串（调用编号、参数、其余历史全部保留）：

| 条件 | 含义 |
| --- | --- |
| `full` | 保留完整历史，不遮任何回执（基线） |
| `drop` | 只遮掉**目标**回执（携带待验证信息的那条） |
| `control` | 改遮另一条净减少相同 token 数的**无关**回执（等长对照） |

`control` 用来排除「输入变短/位置变化本身导致失败」的解释：若 `drop` 失败而 `control` 通过，失败可归因到目标回执携带的具体信息。

## 两个任务各自说明了什么

- **config-version → `only_target_drop_failed`**：版本号只存在于 `app.cfg` 的回执里。`drop` 遮掉它后模型答 `unknown`（失败），而 `control` 遮掉等长的 `notes.txt` 回执仍答 `3.7.2`（通过）。结论：关键信息确实由目标回执携带，失败不能归因于输入变短。
- **license-check → `passed_after_drop`**：分叉点遮掉的是不携带答案的 `readme.txt` 回执，license 在仍然可见的 `manifest.json` 回执里，三种条件都答 `MIT`。结论：遮回执本身不必然导致失败，失败要归因到具体信息。

## 自己复现

```sh
.venv/bin/python -m rolo.demo          # 终端输出即 output.txt 的内容
.venv/bin/python -m rolo.demo --json   # 机器可读报告即 result.json 的内容
```

运行是确定性的（除时间戳/耗时和随机输出目录名外，两次运行的判分、答案、轨迹完全一致）。完整证据（`requests.jsonl`、`tools.jsonl`、`events.jsonl` 等）默认写入 `artifacts/demo/run-*`，可用 `--out` 指定目录。
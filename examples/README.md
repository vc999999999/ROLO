# ROLO 产出样例

不跑代码也能看懂 ROLO 记录什么、判什么。所有样例都由仓库内真实代码生成：会话执行器 `rolo/demo.py::run_session`（与真实 Capture 相同的证据布局）、硬判分 `rolo/checks.py`、屏蔽对照 `rolo/retention/`。全程零 Docker / 零权重 / 零 Node / 零网络。

## 目录索引

- [`trajectories/`](trajectories/) · 14 条样例工具轨迹，每条一个子目录，内含缩进 JSON（`trajectory.json`）。字段：任务与虚构文档原文 → 逐轮**模型可见输入 messages**、模型输出、工具调用与沙箱回执（含 exit code）→ 最终答案 → 硬判分结果（`hard_checks` / `passed`）。`trajectories/index.json` 是全部样例的机器可读清单。
- [`retention-comparison/`](retention-comparison/) · 一次真实的 full/drop/control 回执屏蔽对照：完整终端输出 `output.txt` + 机器可读报告 `result.json` + 中文说明 [README](retention-comparison/README.md)。
- [`generate.py`](generate.py) · 轨迹生成脚本（可复现）。用法：`.venv/bin/python examples/generate.py --force`（拒绝覆盖已有目录，`--force` 才会重建）。原始证据布局写入临时目录，交付的 `trajectory.json` 是其中逐轮输入/回执/判分的人类可读摘录。

## 样例任务清单

| id | 一句话说明 | 轮数 | 结果 |
| --- | --- | --- | --- |
| [t01-service-version](trajectories/t01-service-version/trajectory.json) | 读一份服务配置回答版本号 | 2 | 通过 |
| [t02-license-lookup](trajectories/t02-license-lookup/trajectory.json) | 读 package.json 查 license 字段 | 2 | 通过 |
| [t03-order-total](trajectories/t03-order-total/trajectory.json) | 读订单 CSV 并对数量列求和 | 2 | 通过 |
| [t04-deploy-port](trajectories/t04-deploy-port/trajectory.json) | 先读部署配置再读路由表，回答监听端口 | 3 | 通过 |
| [t05-config-diff](trajectories/t05-config-diff/trajectory.json) | 对比两个节点配置，找出唯一差异项的取值 | 3 | 通过 |
| [t06-retry-budget](trajectories/t06-retry-budget/trajectory.json) | 读两份配置并计算 max_retries × retry_window_seconds | 3 | 通过 |
| [t07-service-owner](trajectories/t07-service-owner/trajectory.json) | 读 owners.json 查某个服务的负责团队 | 2 | 通过 |
| [t08-missing-plan](trajectories/t08-missing-plan/trajectory.json) | 第一次 read 命中不存在的文档（exit 1），改读备用文档后答对 | 3 | 通过（含失败工具调用） |
| [t09-region-quota](trajectories/t09-region-quota/trajectory.json) | 读三个区域配置，回答配额最大的区域名 | 4 | 通过 |
| [t10-threshold-check](trajectories/t10-threshold-check/trajectory.json) | 读上限配置与用量日志，判断是否超限 | 3 | 通过 |
| [t11-build-status](trajectories/t11-build-status/trajectory.json) | 读构建日志回答构建状态 | 2 | 通过 |
| [t12-stale-version](trajectories/t12-stale-version/trajectory.json) | scripted 模型读错文档，答了归档配置里的过期版本 | 2 | 失败 |
| [t13-license-not-found](trajectories/t13-license-not-found/trajectory.json) | 两份已读文档都没有 license 字段，答 unknown | 3 | 失败 |
| [t14-sum-slip](trajectories/t14-sum-slip/trajectory.json) | scripted 求和只算了第一行就停（模拟计算失误） | 2 | 失败 |

失败样例演示的正是硬判分的价值：`exact_answer` 只看最终答案是否精确匹配，会话核对（`check_session`）另行确认逐轮请求、回执与事件一致——工具调用本身成功不代表任务成功。

## 许可声明

本目录全部内容（虚构文档、任务、答案、生成脚本与运行输出）均为本仓库原创虚构数据，不含真实个人信息、密钥或第三方版权内容，以 **CC0 1.0 Universal（公有领域 dedication）** 发布；随仓库分发时亦兼容仓库根目录的 MIT 许可证。可自由复制、修改与再分发，无需署名。

样例仅演示流程与判分口径，scripted 模型不代表任何真实模型的能力。
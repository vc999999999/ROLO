# SkillFlux 应该在哪一层采集 Agent 训练数据？

2026 年 12 月 14 日 · [需求 22](https://github.com/vc999999999/Skillflux_Cloudflare/pull/22) · [按用例查看数据](./probe-results.json)

> 这是选型时的实验记录。当前方案见 [v0.4 实现计划](../../docs/implementation-plan.md)（首版改用“Pi + 只读扩展 + 宿主机薄代理”，暂未引入 Verifiers 调度层）。

**建议首版采用 Verifiers 调度，Pi 执行，Pi 扩展记录工具事件，宿主机记录实际转发的请求。** 独立评分指定 `isolated`。Roller 的请求核对和导出流程值得借鉴。当前 Pi 执行日志转训练样本的路径有兼容问题，不宜直接接入生产。

这次最影响选型的发现有两个。Roller 的原生采集比之前根据历史会话导入得到的判断更强。Verifiers 的默认轨迹又不足以直接交付训练。单独加一个事件监听扩展就补上了本例中长输出缺失的大部分，无需先接管整个 Agent 循环。

## 一、检查范围

| 本地仓库 | 当前提交 | 实际调用路径 | 相关测试 |
|---|---|---|---|
| [Roller](https://github.com/Valen-Team/Roller/tree/a02c31ecda1dc08becfab94e1ca441d89522c679) | `a02c31e` | Node 22.22.0，Pi 1.6.1，SDK 桥接器、请求代理、采集清单、ACTF 和 SFT 转换 | 311 通过，另有 158 个子测试通过 |
| [verifiers](https://github.com/PrimeIntellect-ai/verifiers/tree/c4b037f990535e22eed5dd77febef1e0537ac953) | `c4b037f` | Node 24.22.3，Pi 1.5.2，pi-acp 0.0.34，Python ACP 客户端、InterceptionServer、Trace | 150 通过，1 个可选 Harbor 测试因未装依赖跳过 |

两个目录都在 skillflux 同级，浅克隆 main，当前提交全部文件在本地。测试通过 PYTHONPATH 加载克隆的源码。测试组覆盖 Pi、轨迹、重试、采集、评分、导出等选定模块，数量不用于比较项目质量。

在 macOS arm64 上实跑 Pi 的 read 和 bash 工具。本机回环端点按预设顺序返回工具调用和答案，记录到达端点的 JSON 请求。以此验证记录能否对应实际输入与输出，不能据此推断模型能力或 Skill 增益。两个项目使用各自的默认工具集和不同版本的 Pi。带 Skill 的用例预先指定读取路径。

本机缺少可用的 Docker。实验将容器路径映射到临时目录，Verifiers 用本地文件操作代替 Runtime 部分接口，直接调用 ACP 会话和结束处理。Roller 使用真实 SDK 桥接器和 Unix 套接字，显式启用 `capture_calls` 与 `capture_debug=full`。未跑完整容器调度、隔离评分、付费模型或训练集群。只读监听器在临时目录试验，未改上游代码。

## 二、同一个任务，两套输出

CSV 三行金额为 120、380、500。判定脚本单独相加得到 1000。每次任务都创建、覆盖、删除一个临时文件，再产生带首尾标记的长输出。下表的“请求数”是测试端点实际收到的请求数。

| 用例 | 两边各自的请求数 | 最后模型消息 | Roller 原始采集 / 默认转换 | Verifiers 的 last_reply |
|---|---:|---|---|---|
| 有 Skill，正确回答 | 3 | 1000 | 完整 / 转换失败 | 含 Skill 路径与答案 |
| 无 Skill，正确回答 | 2 | 1000 | 完整 / 转换失败 | 1000 |
| 有 Skill，故意漏算 | 3 | 500 | 完整 / 转换失败 | 含 Skill 路径与答案 |
| Verifiers 加只读扩展，有 Skill | 3 | 1000 | 未用于此组 | 仍含 Skill 路径与答案 |

三组配对实验加一组扩展实验，每轮共 7 次任务、19 次模拟模型请求。复测脚本在另一临时目录完整重跑一轮，汇总数据仅工具文本长度随路径从 51,354 变为 51,369 字节，其余检查项一致。两份实现都能在工具动作后把 Skill 正文带入后续请求。Verifiers 首次请求里包含 Skill 描述，Roller 的原生自动发现已关闭，任务提示给出了文件位置。带 Skill 的实验在第 2、3 次请求才出现正文标记。“已安装”“已读”“请求含正文”要分别记录。

### Roller 的采集和导出要分开看

1. [Pi SDK 桥接器](https://github.com/Valen-Team/Roller/blob/a02c31ecda1dc08becfab94e1ca441d89522c679/src/roller/assets/pi/runner.mjs#L31-L89)记录上下文、请求和原生事件。[Pi 配置](https://github.com/Valen-Team/Roller/blob/a02c31ecda1dc08becfab94e1ca441d89522c679/src/roller/harnesses/pi.py#L45-L65)默认关闭逐调用采集。本实验打开后，[请求代理](https://github.com/Valen-Team/Roller/blob/a02c31ecda1dc08becfab94e1ca441d89522c679/src/roller/harnesses/bridge.py#L426-L449)捕获的 8 份请求与模拟端点收到的请求逐字段相同。清单都为 `complete`。
2. 真实 Pi 在开头发出了 `message_end` 事件，角色为 `system`。[转换器](https://github.com/Valen-Team/Roller/blob/a02c31ecda1dc08becfab94e1ca441d89522c679/src/roller/actf/pi.py#L112-L127)只接收 user、assistant、toolResult，三次均抛出 `Pi message cannot be represented as text-only SFT: system`。[采集流程](https://github.com/Valen-Team/Roller/blob/a02c31ecda1dc08becfab94e1ca441d89522c679/src/roller/harnesses/bridge.py#L650-L665)在这里调用该转换器。[上游测试用例](https://github.com/Valen-Team/Roller/blob/a02c31ecda1dc08becfab94e1ca441d89522c679/tests/test_pi.py#L42-L63)把系统提示写入请求体，缺少触发此次错误的独立事件。
3. 只在每份日志的副本中排除这一条事件，保留请求中的系统提示，三份都能转换，分别得到 7、5、7 条消息。故意给出的错误答案 500 同样进入结果。再只改写工具消息，保持请求原样，这条转换路径仍会输出篡改后的消息。这个诊断只覆盖 ACTF 到 SFT，不代表其他导出或检查器都接受它。正式兼容必须核对每次请求的系统提示和工具定义，不能盲删系统消息。
4. [历史会话导入](https://github.com/Valen-Team/Roller/blob/a02c31ecda1dc08becfab94e1ca441d89522c679/src/roller/importer.py#L895-L916)走独立的 [Pi 调用校验](https://github.com/Valen-Team/Roller/blob/a02c31ecda1dc08becfab94e1ca441d89522c679/src/roller/pi_session_sft.py#L376-L465)。[在线采集后导出](https://github.com/Valen-Team/Roller/blob/a02c31ecda1dc08becfab94e1ca441d89522c679/src/roller/collector.py#L386-L424)有自己的分支。上次历史导入实验的结论不能直接套到这条路径。

### Verifiers 需要补哪一层

- [Pi 适配器](https://github.com/PrimeIntellect-ai/verifiers/blob/c4b037f990535e22eed5dd77febef1e0537ac953/verifiers/v1/harnesses/pi/harness.py#L102-L218)支持原生 Skill。[工具门控扩展](https://github.com/PrimeIntellect-ai/verifiers/blob/c4b037f990535e22eed5dd77febef1e0537ac953/verifiers/v1/harnesses/pi/gate.mjs#L1-L11)处理调用前的授权。要留存执行结果，需要额外订阅 Pi 事件。
- [ACP 客户端](https://github.com/PrimeIntellect-ai/verifiers/blob/c4b037f990535e22eed5dd77febef1e0537ac953/verifiers/v1/acp/runner.py#L112-L126)拼接可见文本，[结束处理](https://github.com/PrimeIntellect-ai/verifiers/blob/c4b037f990535e22eed5dd77febef1e0537ac953/verifiers/v1/acp/__init__.py#L471-L491)再填入 root_reply。[last_reply](https://github.com/PrimeIntellect-ai/verifiers/blob/c4b037f990535e22eed5dd77febef1e0537ac953/verifiers/v1/trace.py#L1023-L1033)优先取它。本地带 Skill 时有启动信息混入回答。训练目标按已提交调用指向的模型消息节点提取，保留原始回答作诊断。多分支时要沿父节点恢复上下文。
- [Trace](https://github.com/PrimeIntellect-ai/verifiers/blob/c4b037f990535e22eed5dd77febef1e0537ac953/verifiers/v1/trace.py#L688-L723)保存调用和消息图。全局工具表以同名工具的最新定义为准，重试还可能复用 trace ID。保存每次请求的工具定义和请求体，用来源 ID 与 attempt 绑定我们自己的运行 ID。
- 第七组增加 Pi 事件监听。3 次请求的 Pi 发送前载荷与测试端点 JSON 只有 model 字段不同，消息、工具相同。建议另存代理实际发出的请求及每次重试，避免把插件得到的载荷当成最终发送值。

## 三、训练数据覆盖情况

| 数据 | 本次结果 | 采集端动作 |
|---|---|---|
| 原始输出 | Roller 原生事件与 Verifiers 加扩展后均取到 184,379 字节的合并文本，与已知合成输出完全相同。Verifiers 默认 Trace 缺首部标记 | 存 `tool_execution_end.result.structuredContent.output`、退出码和截断信息。此次 stdout 184,367 字节、stderr 12 字节，框架合并后无法按流还原。需要分流时在进程读写处采集 |
| 模型可见输入 | 端点收到的工具文本为 51,354 字节，含截断说明和路径。与两边对应的工具返回文本一致。路径长度变化会影响字节数 | 按调用 ID 关联每次请求，只用该次实际出现的部分构造上下文。未送达的结果单列 |
| 工作区 | 文件在一次 bash 内创建、覆盖后删除，最终目录中已消失。当前检查未取得完整的中间状态 | 要求逐次修改证据的任务加文件事件记录，并标注缺口。仅靠结束快照不能重建 |
| 评分 | 本次另写脚本重算和。Roller [评分器](https://github.com/Valen-Team/Roller/blob/a02c31ecda1dc08becfab94e1ca441d89522c679/src/roller/benches/base.py#L19-L34)可在任务容器运行，也有复制指定文件到采集进程的路径。Verifiers [默认共享环境](https://github.com/PrimeIntellect-ai/verifiers/blob/c4b037f990535e22eed5dd77febef1e0537ac953/verifiers/v1/configs/scoring.py#L50-L55)，支持[独立环境恢复产物](https://github.com/PrimeIntellect-ai/verifiers/blob/c4b037f990535e22eed5dd77febef1e0537ac953/verifiers/v1/grading.py#L234-L242) | 显式选 isolated，只向干净评分环境交付声明的文件。容器实跑待验 |
| 成本 | 模拟端点有 usage，无价格。Roller 的 [Pi 使用量统计](https://github.com/Valen-Team/Roller/blob/a02c31ecda1dc08becfab94e1ca441d89522c679/src/roller/actf/pi.py#L228-L252)输出 0.0，Verifiers 的调用 cost 为 null | 缺价格按未知保存。独立记录请求、重试及实际费用，按合格样本计算成本 |

## 四、首版验收建议

先做一项能自动验算的表格任务。原始证据保留工具事件、真实请求与回复、工作区变更及评分输入。成功示范只选上下文可核对、目标动作合格、评分通过且具备训练授权的片段。错误轨迹保留给纠错和偏好数据处理，分开标注。用未送达的工具结果、请求重试、漏行、长输出和中间文件消失作为回归用例。

独立的 Verifiers 评分容器、分流采集、文件事件、重试计费是下一轮需要实跑的四项。没有按 token 的采样记录时，保留为监督微调或行为蒸馏候选，不据此宣称可直接做在线强化学习。

# ROLO · Agent 记忆数据包

打开 `report.html`，选一笔业务展开查看。建议从 Q01–Q03 的同码跨项目对照、Q07–Q08 的新规生效和 Q09–Q10 的过期边界开始。点击通知编号看来源，点击请求记录进入本地证据目录。报告无需联网。所有业务均为合成场景，Agent 使用真实本地模型和 Pi 工具调用，未进行训练。

## 数据

| 路径 | 用途 |
| --- | --- |
| `DESIGN.md` | 样本价值、实验条件、判分口径与限制 |
| `data/comparisons.csv` | 每笔业务的三组结果与引用，UTF-8 带 BOM |
| `data/memories.jsonl` | 全部来源通知、写入、跳过与拦截，含原文及凭证 |
| `data/decisions.jsonl` | 逐会话提交、提交前已送达的记忆、预期与复核结果 |
| `data/metrics.json` | 汇总与逐笔胜负编号 |
| `plan.json`、`answer_key.json` | 预先登记的场景和独立答案。严禁把答案表提供给待测模型 |
| `sessions.jsonl`、`environment.json` | 实际执行顺序、工具状态、运行时间、模型与代码摘要 |
| `evidence/runs/`、`evidence/blobs/sha256/` | 每轮物理请求、响应、Pi 消息、工具回执、状态和原始对象 |

结算金额、依据编号和提交动作分别核验。每个 `source` 是同批次的通知编号。同名工具调用 ID 在不同会话会重复，关联时请同时使用会话 ID 和调用 ID。缺证而暂停的业务仍未结算。属于同一项目和通知的样本有关联，不适合按行随机切分或用作独立统计样本。

## 离线核验

解压后同级有一个批次目录和一个 `.pub` 公钥。使用包内程序前，请通过可信渠道核对整个 ZIP 或公钥的 SHA-256。公钥与数据一并搬运，单独依靠压缩包无法认证签名者。

下列命令从解压出的批次目录内执行。使用 Python 3.12，在包外创建环境。已有匹配的 cryptography 可跳过安装。离线机需事先准备好该依赖，或用本地 wheel 安装。保持签名目录只读。

```sh
batch="$PWD"
work="$(mktemp -d)"
python3.12 -m venv "$work/venv"
python="$work/venv/bin/python"
"$python" -m pip install -r "$batch/reader/requirements.txt"
cd "$batch/reader"
"$python" -B -m rolo.memory.bundle "$batch" --key "$batch.pub"
```

程序先验签、逐文件校验哈希，再从 Pi 事件、物理请求和已执行的工具回执重建三个条件下的记忆与结算，逐字节比对所有数据视图和 HTML 报告。复核无需权重、Docker、Node 或外部 API，不运行历史模型生成的命令。默认检查 token 数量和请求链。另有锁定的教师分词器及 transformers 时，可加 `--tokenizer-dir` 指向其目录进行逐 token 检查。

`manifest.json` 与 `manifest.sig` 是清单与分离签名。请在批次目录外做笔记，修改或新增签名目录内的文件会触发验签失败。仅限内部研究复核，未授予公开再分发或训练许可。

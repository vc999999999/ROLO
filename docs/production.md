# 多 Skill 数据采集与本地审核

这个流程适合有明确输入、能独立判定结果的任务。目前覆盖 Python 排错、测试先行、Excel 公式修复、响应式单页和浏览器交互五类。模型在至少五份原版 Skill 的名称和描述中选择，也可以明确跳过。首轮只做选择，下一轮才收到所选指南和工作工具。每次尝试使用独立的断网容器，记录原始消息、工具反馈和文件快照。

按 [P0 环境](p0.md) 安装 Python、Node 依赖和 Docker 基础镜像。远程批量采集不加载本地教师权重。下面的接口测试只访问本机回环地址。网页任务另需 Chromium 镜像。

```sh
.venv/bin/python -B -m unittest discover -s tests -p test_production_api.py -v
docker build --platform linux/arm64 -t rolo-batch:1 -f sandbox/production.Dockerfile sandbox
ROLO_BROWSER_TESTS=1 .venv/bin/python -B -m unittest discover -s tests -p test_production.py -v
```

## 批次输入

批次放在 Git 忽略的 `artifacts/production/<批次名>/` 下。代码仓库不附带第三方 Skill、模型权重和私有轨迹。输入由采集方准备，先完成许可检查再冻结。

| 路径 | 内容 |
| --- | --- |
| skills/ | 按 Skill 名分目录的原始内容和资源 |
| sources.lock.json | 来源数组。每项含 name、repo、root、revision、license、license_path 和 files。每个文件保存批次相对 path 和 sha256 |
| prompts/*.jsonl | 每行一题。task_id、template_id、category、kind、split、expected、prompt、seed、web、inputs 和 check。inputs 是文件名到 Base64 的映射 |
| frozen.json | source_lock 是来源清单原始字节的 SHA-256。questions 按任务 ID 保存 rolo.storage.canonical 规范化后的题目摘要 |
| target.lock.json | 用于加载验证的 base_model、revision 及分词器逐文件 sha256 |

正例使用 train 或 validation，负控使用 control 且 expected 为空。题目分区、预期选择和判定规则不会随提示发送给教师。任务 seed 只决定候选顺序。没有采集到的生成种子、缓存细节和 token 计数均记为 null。每题重新建立会话，远程服务仍可能对共享前缀计费或命中缓存。重放针对已记录的动作，不能证明模型在去掉指南后仍会独立生成这些动作。

## 独立试点与预检

下面从已有题库复制 3 道指定题及锁定资源。原批次保持不变，新目录不含历史运行、审批、密钥或模型权重。也可直接在自己准备好的批次中选择一份冻结队列。

```sh
umask 077
batch=artifacts/production/xlsx-pilot
.venv/bin/python -B -m rolo.production.pilot artifacts/production/batch-001 "$batch" b001-003 b001-008 b001-013
queue="$batch/prompts/queue.jsonl"
.venv/bin/python -B -m rolo.production.collect "$batch" "$queue" --run first --dry-run
```

预检会核对来源、指南和题目摘要，检查费用表参考净额。不会新建运行目录或请求 API。预检无法判断账户权限、余额或生产环境速率。

## 选择教师

OpenAI 官方地址默认使用 [Responses](https://developers.openai.com/api/docs/guides/function-calling)。以下为 [GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra) 示例。先让本机的密钥管理器将凭证注入 `ROLO_REMOTE_API_KEY`，或用 `--remote-key-env OPENAI_API_KEY` 指向已有的环境变量。不要将凭证放在仓库、命令行参数、URL 或聊天里。

```sh
export ROLO_REMOTE_URL=https://api.openai.com/v1
export ROLO_REMOTE_PROVIDER=OpenAI
export ROLO_REMOTE_MODEL=gpt-6.3-astra
export ROLO_EXPECTED_MODEL=gpt-6.3-astra
.venv/bin/python -B -m rolo.production.collect "$batch" "$queue" --run first --protocol responses
.venv/bin/python -B -m rolo.production.audit "$batch" first
.venv/bin/python -B -m rolo.production.preview "$batch" first --out "$batch/review"
```

- 收费从实际采集开始。每轮默认上限 4096 个输出 token，每题最多 12 轮。首个异常会停止队列，已完成的结果保留。网络中断后，即使没有收到用量，服务端也可能收费。换运行名时只选择需要重试的题。
- Responses 使用流式接口、`store=false`、中等推理强度和单工具调用。只有收到完成事件才执行动作。Pi 在本地使用 Chat Completions 格式，私有记录同时保存发送给服务端的真实请求和原始流，审核时逐轮比对。跨题不传递历史。
- 其他兼容服务可用 `--protocol chat-completions-sse`。支持基础地址、以 /v1 结束的地址或完整端点。公网只接受 HTTPS。本机隧道允许回环 HTTP。按接口选择 `--max-tokens-field max_tokens` 或 `max_completion_tokens`。Responses 使用原生 `max_output_tokens`。
- 指定 `ROLO_EXPECTED_MODEL` 时，缺失或不同的服务返回名会中止采集。使用别名时请填写服务实际返回的版本。未设该项时，缺失的返回名会标成未知。请求名、服务返回名、服务商及采集日期分别保存，远程返回名只能证明服务端的声明。
- 远程服务能看到题目、候选描述、选中的指南正文、工具说明与可见反馈，反馈可能包含输入文件内容。确保有权发送这些材料。离线容器仅负责工具和重放。私有原始记录可能含工作文件及服务返回的加密上下文，严禁直接上架。
- `--baseline` 跳过指南选择，使用新运行名采集无指南对照。此选项会额外请求模型。它与单纯的工具重放是两种不同的验证。

## 审核与单题下载

- `runs/first/` 保留每次尝试。中断记录留在原目录，换新运行名重试。禁止改写原始输入和历史结果。
- `checked/first/` 逐条记录选中、实际交付、独立验收、移除指南后重放的结果。浏览器设计任务另存两种尺寸的截图。代码题必须能复现旧错误并在修改后实际执行测试。工作簿用 Calc 重算原输入和变更输入。
- `review/review.zip` 为本地审核包，含逐题 ZIP、样本索引、整理后的消息、历次尝试状态和文件哈希。每题包含允许交付的输入和成品、验收规则、检查结果、模型收据、工具定义及已移除指南的轨迹。若工作簿回复含临时下载链接，则在整理副本中换成文件名，原始请求和回复不变。
- 只审核 eligible 为真的候选。核对原题、操作顺序、最终回复、目标文件、工具反馈、错误标签和隔离重放。设计题还要目视核对移动端和桌面端。每个决策写入 `reviews/`，绑定样本、监督和审计记录三份摘要。修改任一文件后旧决策失效。

```sh
.venv/bin/python -B -m rolo.production.review "$batch" first "$task_id" --reviewer "$reviewer" --approve "$reason"
```

不接受时把 `--approve` 换为 `--reject`。理由要能说明具体问题。一个任务或模板只通过一条。被拒绝、未完成和负控保留在批次内，均不作为正向示范。

## 生成两个平台的本地交付文件

先确认本批任务、成果和模型输出能否用于公开分发、训练和商业使用。上游指南许可证、模型服务的合同和数据集授权分别适用。使用 OpenAI 时核对[适用的服务条款](https://openai.com/policies/services-agreement/)，特别留意竞争模型开发限制与例外。仅在本批已完成审核、具备相应权限后使用 `--authorized-cc-by`。命令只写本机文件，不上传。

当前 SkillFlux v2 读取验证使用锁定修订的 Qwen3-4B 分词器，与生成轨迹的教师模型分开记录。将 `tokenizer` 指向含 target.lock.json 所列文件的目录，`reader` 指向独立 Python 3.12 环境中的 Python 可执行文件。该环境需安装 transformers 5.27.1、tokenizers 0.23.3、numpy 2.5.5 和 torch 2.8.0。验证会检查 token 掩码并在 CPU 加载张量，不加载权重、不训练，证据等级为 load_verified。

```sh
.venv/bin/python -B -m rolo.production.release "$batch" \
  --tokenizer "$tokenizer" --reader-python "$reader" \
  --key artifacts/production/keys/issuer.key --version 0.1.0 \
  --out "$batch/delivery/release-0.1.0" --authorized-cc-by
```

SkillFlux 输出包含可合并进空目录的 `web/data/`、ZIP、整包签名和 PEM 公钥。每个版本的 manifest.json 另附 Ed25519 签名。登记状态 published 是网站构建器识别可见版本的字段。此命令只写本地文件。保管私钥，独立传递公钥指纹。仅用 `--partial` 做临时目录验证时，不会生成交付 ZIP。

```sh
.venv/bin/python -B -m rolo.production.verify_release "$archive" --key "$public_key" --fingerprint "$fingerprint"
```

Hugging Face 的本地目录在输出目录内的 `huggingface/<slug>/`。它从已验签 ZIP 生成，包含独立的数据卡、分区索引、[STS 会话轨迹](https://huggingface.co/docs/hub/main/session-traces-format)、单题 ZIP 和校验清单。两个渠道的同一样例使用完全相同的 ZIP 字节。单题中可查看已公开的验收用例，保留测试题应另行保管。

SkillFlux 只为审核通过且入选预览的训练样本提供轨迹链接，最多 3 条。验证集不进入训练预览。在站点的临时副本合并 `web/data/training/` 和 `web/data/training-trust.json`，再运行目录验证及静态构建。正式站点若已有条目、公钥或撤回记录，必须先合并并核对版本。切勿整目录覆盖。公开包中只提供去掉原指南的动作、必要输入、监督标签、独立练习和核验摘要。原始模型请求、保留测试题、内部审核意见与密钥留在本地。

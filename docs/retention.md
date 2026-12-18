# 工具回执要在上下文里留多久

`rolo.retention` 让同一个 Pi 智能体在相同的文件状态下，带着不同的可见历史重新行动。它保留第一次执行的完整记录，也保留随后各组新产生的工具调用、推理文本和验收结果。可以用一条命令检查某次决策，或沿着原轨迹逐轮检查同一条回执。

这一入口使用本地 MLX 模型，不加载 Skill，不调用付费接口。现有 P0、记忆实验和远程批量采集命令保持独立。

## 先跑一条真实查询

在仓库根目录运行。采集已在 Apple Silicon、Python 3.12、Node.js 22.19 以上版本和仓库锁定的 Qwen3-8B-4bit 上验证。首次下载教师权重约 4.6 GB。已有运行环境可以直接从 `out=` 那行开始。

```sh
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r config/requirements.lock
npm ci --ignore-scripts --no-audit --no-fund
.venv/bin/python -B -m rolo.fetch teacher

out=artifacts/retention/first
.venv/bin/python -B -m rolo.retention collect "$out" --demo --dry-run
.venv/bin/python -B -m rolo.retention collect "$out" --demo --kv fork --kv-mib 128
.venv/bin/python -B -m rolo.retention verify "$out" --key "$out.pub"
cat "$out/summary.json"
cat "$out/comparisons.jsonl"
```

`--demo` 读取当前检出的两份 Python 锁文件，要求模型查出 `mlx-lm` 的版本。程序直接从文件提取答案，判分字段不发送给模型。演示只检查流程，不能用作能力基准。若模型猜错或没有调用工具，结果中可能没有分支。输出目录和同名 `.pub` 必须全新。预检只检查输入和设置，不创建批次、不加载权重、不运行容器。

## 用自己的任务批量采集

`--tasks` 接受每行一个 JSON 对象。`task_id` 是批次内唯一的字母数字、连字符或下划线标识，首位为字母或数字。`prompt` 是对模型可见的问题。

**只读文档**适合测试找回某段证据的代价。`documents` 把文档名映射到正文，`read` 只读取这张表。`answer` 是精确答案，比较时去掉回复两端空白。下面从真实依赖中取两条固定记录。换一套分词器，等长对照可能会消失。

```sh
mkdir -p artifacts/retention
.venv/bin/python - <<'PY' > artifacts/retention/pins.jsonl
from pathlib import Path
import json

def pin(filename, package):
    lines = Path('config', filename).read_text().splitlines()
    (row,) = [line for line in lines if line.startswith(package + '==')]
    return row

docs = {
    'runtime.lock': pin('requirements.lock', 'mlx-lm'),
    'storage.lock': pin('requirements-reader.lock', 'safetensors'),
}
task = dict(
    task_id='pins',
    documents=docs,
    prompt='Read runtime.lock first and storage.lock second with the read tool. '
           'Return the two version numbers in that order, separated by a comma, without spaces or package names.',
    answer=','.join(line.split('==')[1] for line in docs.values()),
)
print(json.dumps(task))
PY
out=artifacts/retention/pins-01
.venv/bin/python -B -m rolo.retention collect "$out" \
  --tasks artifacts/retention/pins.jsonl --sweep --kv fork --kv-mib 320 \
  --max-turns 6 --max-tokens 1280
.venv/bin/python -B -m rolo.retention verify "$out" --key "$out.pub"
```

**顺着文件引用查询**更适合跨轮实验。上例中，模型可能在同一轮读完两份文件。这时两条回执同时送达，无法测量间隔。指定 `entrypoint` 后，系统只告诉模型从哪个文件开始，模型可以从回执中找到下一份文件名。该选项只控制名称提示，`documents` 中的全部文档仍可读取。始终用实际的 `delivered_turn` 和 `age_turns` 判断有无跨轮。

```sh
.venv/bin/python - <<'PY' > artifacts/retention/include.jsonl
from pathlib import Path
import json

names = ['requirements.lock', 'requirements-reader.lock']
docs = {name: (Path('config') / name).read_text() for name in names}
(answer,) = [line.split('==')[1] for line in docs[names[1]].splitlines() if line.startswith('numpy==')]
task = dict(
    task_id='lookup-numpy',
    documents=docs,
    entrypoint=names[0],
    prompt='请调用 read 读取 requirements.lock。找到以 -r 开头的那一行后，再次调用 read，'
           '读取这一行指定的依赖文件。请查出第二份文件中 numpy 的版本号。最后只回复版本号本身。',
    answer=answer,
)
print(json.dumps(task))
PY
out=artifacts/retention/include-01
.venv/bin/python -B -m rolo.retention collect "$out" \
  --tasks artifacts/retention/include.jsonl --sweep --no-thinking --kv fork --kv-mib 768 \
  --max-turns 6 --max-tokens 160
.venv/bin/python -B -m rolo.retention verify "$out" --key "$out.pub"
cat "$out/comparisons.jsonl"
```

这一例关闭显式思考，先验证工具回执和分叉。一次本地 Qwen3-8B-4bit 测试中，模型在第一轮查入口文件，第二轮查被引用的文件，第三轮答对。两次保留完整历史的重跑都答对。遮挡同一条入口文件回执时，观察到两种结果。

| 分叉轮次 | 模型当时可见的证据 | 实际结果 |
| --- | --- | --- |
| 第 2 轮 | 看不到入口文件中的引用路径 | 猜错文件名，重读入口文件后仍答错 |
| 第 3 轮 | 已收到第二份文件的正文 | 直接答对 |

这两个时点均没有等长对照。只凭这个样本不能制定通用的缓存保留期限。若需同时采集显式推理，请去掉 `--no-thinking` 和 `--max-tokens 160`，改用新目录。不同设置可能产生不同的行为。

**文件和浏览器任务**可以沿用[批量采集题库](production.md)的 `prompts/*.jsonl`。使用 `inputs` 的 Base64 文件和 `check` 验收规则，支持 `exact`、`python`、`workbook`、`browser` 和 `design`。这些任务会执行输入中的代码和模型操作，只运行来源可信的题库。每组都在全新断网容器里重建起始文件，走无指南路径。默认镜像为 `rolo-p0:1`，网页任务用 `--image rolo-batch:1`。同一批次共用一个镜像，实际镜像 ID 会写入设置。

```sh
docker build --platform linux/arm64 -t rolo-p0:1 sandbox
queue=artifacts/production/xlsx-pilot/prompts/queue.jsonl
.venv/bin/python -B -m rolo.retention collect artifacts/retention/workbook-01 \
  --tasks "$queue" --max-turns 12 --context 16384 --kv off
```

## 分叉规则与判读

1. 原始会话 `source` 只跑一次。模型正常结束并通过所有检查，才会产生可比较的分支。失败轨迹照常保留。
2. 默认在最后一个请求前，选择当前输入中最早成功送达、非空且遮挡后会改变输入 Token 的回执。可在任务中指定 `"target_call_id": "call_1_0"` 和 `"fork_turn": 3`。轮次从 1 开始，最早可在第 2 轮分叉。指定目标不可用时不会替换成其他目标。
3. `--sweep` 固定同一个目标，从首次送达到指定轮次逐轮分叉。`age_turns` 为当前轮次减首次送达轮次。一次原始运行可以产生多条有相关性的对照，拆分数据集时按原题分组，避免同题分支分散到不同集合。
4. 每组在全新会话中回放分叉前的响应，重新执行工具，逐项核对请求、回执和文件状态。分叉轮起清空模型缓存，分别重新推理。解码使用温度 0，相同轮次使用同一个种子。原轨迹后半段不会发给模型。
5. `full` 保留历史，`drop` 只把目标工具消息的正文换成空串，`control` 只遮另一条导致输入序列净减少相同 Token 数的回执。没有等长候选就省略对照。`--control-tolerance` 可放宽容差：整数为最大 Token 差（如 `8`），`[0, 1)` 的小数为相对目标净减少量的比例（如 `0.05`），默认 `0` 仍要求完全等长。配对结果记录在 `control_match`（`exact`/`tolerance`/`none`）与 `control_token_diff`；`drop` 分支另统计 `target_resource_reaccessed`，识别写法不同但读取同一资源的重试。回执原文、调用编号、参数、角色和文件均保留。遮挡一直持续，模型可以再次调用工具，新回执正常送达。

`comparisons.jsonl` 的每行包含原题、决策点、各组检查、分叉以后的请求数、工具次数和 Token 用量。`first_action_changed` 比较第一条助手消息，含最终答复或工具调用。`same_call_again` 统计 `drop` 在分叉后以相同名称和参数再次成功执行目标工具的次数。它无法识别写法不同但效果相同的命令。

| `outcome` | 该次运行能说明什么 |
| --- | --- |
| `source_failed` | 原始执行答错或没有正常完成，没有分叉 |
| `no_eligible_observation` | 原题通过，但指定轮次或回执不可用 |
| `incomplete_branch` | 有分支截断、工具循环未正常结束或输出解析出错，不能据此判为信息缺失导致失败 |
| `baseline_not_reproduced` | 完整历史重跑没有通过，缺少稳定基线 |
| `passed_after_drop` | 遮掉目标后仍能通过，可能重新查询过 |
| `failed_after_drop_unmatched` | 遮掉目标后失败，缺少等长对照 |
| `both_drops_failed` | 两个遮挡组都失败 |
| `only_target_drop_failed` | 完整历史和等长对照都通过，只有遮掉目标的组失败 |

等长只能控制输入净长度。另一个回执的语义也可能影响答案。历史消息、任务描述或工作区里仍可能有同一信息的副本。文本遮挡会改变位置和后续计算。本实验没有直接逐出注意力缓存，也没有测量学生模型训练收益。

## 从一次请求追到原始证据

- `settings.json` 记录教师版本、文件摘要、代码摘要、Pi 依赖、引擎、种子、容器和预算。`tasks.json` 含问题、输入及判分字段，须与可见消息分开使用。
- `summary.json` 区分题数、决策点数、各类结局、真实请求、截断和前缀回放。`turns.jsonl` 用 `task_id`、`session_id`、`request_id` 和 `parent_request` 连接原始决策与各组。`origin=prefix_replay` 的行用 `replay_of` 指向原始请求，不能重复计入新样本。`observations` 记录每轮哪些回执仍可见，`actions` 连接原始工具输出。
- 每行 `evidence` 指向该会话目录。`requests.jsonl` 存有实际助手消息和显式 `reasoning_content`。仅记录模型确实输出的完整思考段，缺失标为 `absent`，未闭合在逐轮索引中标为 `incomplete`。`tools.jsonl` 保留工具参数、原始结果、首次送达内容及前后状态。`request_ref`、`response_ref` 和 `generation_ref` 按 SHA-256 指向该会话的 `evidence/blobs/sha256/`。
- `fork.candidates` 的 `original` 与 `changed` 是实际输入 Token 中从 0 开始、左闭右开的差异区间。它们可能包含分词器在相邻文本边界重新合并的 Token。`removed_tokens` 是净长度差。

以下示例只读新生成的请求，检查输入和输出 Token 数，不打印私有原文。

```sh
.venv/bin/python - "$out" <<'PY'
import json
import sys
from pathlib import Path
from rolo.storage import Evidence, lines

root = Path(sys.argv[1])
for row in lines(root / 'turns.jsonl'):
    if row['origin'] != 'native_mlx':
        continue
    store = Evidence(root / row['evidence'])
    gen = json.loads(store.get(row['generation_ref']))
    print(row['request_id'], len(gen['input_ids']), len(gen['token_ids']),
          row['finish_reason'], row['reasoning'], row['kv']['status'])
PY
```

## K/V、预算与复核

`--kv off` 默认关闭张量保存。`--kv fork` 只保存各分支决策轮的快照，`--kv all` 覆盖所有新推理，均跳过历史回放。`--kv-mib` 默认每批 256 MiB，统计落盘的快照文件和文件头，不包含轨迹和模型权重。超额标为 `budget_exhausted`。如需完整配对，检查各组的 `kv.status` 后再选样。

每个 `kv/*.safetensors` 都来自该次 MLX 调用的实际缓存。第 0 层的键为 `000.K` 和 `000.V`，维度依次为批次、KV 头、输入位置和头维度。只保存输入位置，不含本轮生成段和预分配空位。当前支持稠密的 MLX `KVCache`。不适配的布局标为 `unsupported_layout`，不会离线补造。模型权重的量化位数和缓存精度可不同。

默认开启显式思考，每轮最多生成 2,048 个 Token。`--no-thinking` 默认 1,024 个。`--max-tokens` 可单独调整。`--context` 默认 12,288，必须容纳实际输入和预留生成长度。`--max-turns` 默认为 12，可设 2 至 64。达到生成上限会留下 `length`。若上下文超限、环境漂移或执行异常令采集停止，保留目录排查，未签名的批次不可用作已验证结果。

复核可在只装 `config/requirements-reader.lock` 和 `rolo.fetch teacher --tokenizer-only` 的机器上运行。自有锁文件和权重用 `--lock`、`--weights`，复核对应 `--tokenizer-dir`。保存可信的包外公钥。`verify` 校验签名、文件摘要、分词器、真实输入与输出、工具关联、分叉条件和 K/V 文件头，重新生成三份索引和统计。只读文档重新判分。Docker 任务复核采集时已签名的判分记录，不执行归档中的代码。签名只能验证封包后的完整性。

原始提示、推理文本、文件、答案和缓存都可能带有敏感信息。建议放在 Git 已忽略的 `artifacts/`，输出目录和公钥分开保管。该入口只做本地采集与复核，不自动上传、不训练。

## 回归测试

```sh
.venv/bin/python -B -m unittest discover -s tests -p test_retention.py -v
# 若已构建 rolo-p0:1，可同时验证文件工作区
ROLO_RETENTION_DOCKER_TESTS=1 .venv/bin/python -B -m unittest discover -s tests -p test_retention.py -v
```

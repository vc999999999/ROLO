# 私有采集包离线复核

适用于 ROLO P0 的本地工作簿任务。请保留原包只读。先从可信渠道核对压缩包摘要和包外 Ed25519 公钥指纹，再使用随包代码。验签证明签名后文件未变，不能独立证明签名者身份或数据来源。

## 准备环境

将解包后的批次目录和同名 `.pub` 公钥放在同一目录。以下命令从批次目录内执行。依赖装在包外，`-B` 防止 Python 在签名目录里生成字节码。读取端无需模型权重、MLX、原工程、Pi、Node、API 密钥和原始 Skill 目录。

```sh
batch="$PWD"
key="$batch.pub"
work="$(mktemp -d)"
python3.12 -m venv "$work/venv"
python="$work/venv/bin/python"
```

`verify --seal` 随批次提供读取代码、分词器和依赖清单。若另有匹配当前平台的离线依赖目录，可全程断网安装。下面以 macOS 14 及以上、Apple Silicon、CPython 3.12 为例。

```sh
"$python" -m pip --disable-pip-version-check --no-cache-dir install --no-index \
  --find-links "$batch/../wheels-macos-arm64-py312" -r "$batch/reader/requirements.lock"
"$python" -m pip --disable-pip-version-check check
```

只有签名批次和公钥时，请在断网前使用下面的命令安装相同依赖。

```sh
"$python" -m pip install -r "$batch/reader/requirements.lock"
"$python" -m pip check
```

独立复判另需 Docker 和原评分镜像。比对 `docker image inspect rolo-p0:1 --format '{{.Id}}'` 的结果和 `environment.json` 的 `image`。仅当镜像缺失时，才从可信归档导入，例如执行 `docker image load -i ../rolo-p0-linux-arm64.tar`。若同名标签已指向另一镜像，请先保留已有标签。

## 验证与查看

```sh
cd "$batch/reader"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$python" -B -m rolo.verify "$batch" --key "$key" --regrade
"$python" -B -m rolo.inspect "$batch" --key "$key"
"$python" -B -m rolo.inspect "$batch" --key "$key" --job job-01 --turn 1
"$python" -B -m rolo.inspect "$batch" --key "$key" --job job-01 --step 0 --restore "$work/initial"
```

省略 `--regrade` 可在没有 Docker 时检查签名、包内文件、源序、物理请求和样本标签。`regraded` 统计重新判分的原始尝试和已通过重放的产物。没有输出文件的尝试也会重新判分。复判不执行历史命令。还原第 k 次实际工具调用后的文件时，使用 `--step k` 并选择一个全新目录。

先看 `quality/metrics.json` 和 `quality/decisions.jsonl`，再按 `trace_id` 对照 `trajectories/` 与 `evidence/runs/`。`traces.jsonl` 记录签名前状态，最终采集覆盖级别在验签后的 `seal.json`。产物评分和覆盖级别分别判定。仅在有通过检查的私有示范时生成 `review/`，仍需人工审核。请勿将原始证据包公开或直接用作训练集。

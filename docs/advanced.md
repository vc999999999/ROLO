# 可选重型流程（Advanced）

ROLO 的默认路径是本地小模型的工具轨迹与反事实屏蔽实验：`rolo.retention`（collect/demo/verify）、`rolo.checks`、`rolo.sandbox`。跑通这些**不需要**接触 Ed25519 发布签名、release 审核或 Hugging Face / SkillFlux 导出。以下流程全部可选，按需使用；入口命令与既有版本完全一致。

## 核心路径与签名边界

- `rolo/checks.py`、`rolo/sandbox.py`、`rolo/inference.py`、`rolo/capture.py` 顶层不 import 任何 `production/release`、`production/huggingface` 或 `export_public` 模块。
- `rolo/retention/trial.py` 内部使用 `Ed25519PrivateKey.generate()` 为每个私有批次生成一次性密钥并自签自检（`rolo/manifest.py` 的 `sign_inventory` / `verify_signature`）。这是**本地批次完整性校验**，不是对外发布签名，也不扩张签名能力；`settings()` 中对 `production/audit.py` 等文件做 SHA-256 代码指纹属于证据完整性记录，同样保留。
- retention 依赖 `production/audit.py`、`judge.py`、`session.py` 做任务判分与工作区隔离，这些是轻量执行模块，不会连带加载 release / huggingface。

## 可选流程一览

### 1. Ed25519 离线验签（私有批次）

```sh
.venv/bin/python -m rolo.verify "$batch" --key "$key" --seal      # 封包并生成随包读取代码
.venv/bin/python -m rolo.verify "$batch" --key "$key" --regrade   # 离线复判（需 Docker 评分镜像）
.venv/bin/python -m rolo.inspect "$batch" --key "$key"            # 验签后查看轨迹
```

详见 `docs/offline.md`、`docs/p0.md`。签名实现位于 `rolo/manifest.py`（能力保持不变）。

### 2. Production 采集 / 审核 / release（SkillFlux v2 发布包）

```sh
.venv/bin/python -m rolo.production.collect "$batch" "$queue" --run first
.venv/bin/python -m rolo.production.review "$batch" first "$task_id" --reviewer "$r" --approve "$reason"
.venv/bin/python -m rolo.production.release "$batch" \
  --tokenizer "$tokenizer" --reader-python "$reader" \
  --key issuer.key --version 0.1.0 --out "$out" --authorized-cc-by
```

release 只写本机文件，不上传；需要独立 Python 3.12 读取环境。详见 `docs/production.md`。

### 3. Ed25519 发布包独立验签

```sh
.venv/bin/python -m rolo.production.verify_release "$archive" --key "$public_key" --fingerprint "$fingerprint"
```

用包外锁定的 Ed25519 公钥验证 ZIP，不解压执行。

### 4. Hugging Face 本地镜像

`rolo.production.release` 封包（seal）时自动调用 `rolo/production/huggingface.py` 的 `mirror()`，从已验签 ZIP 派生 `huggingface/<slug>/` 本地目录（数据卡、STS 轨迹、校验清单）。不单独上传。

### 5. SkillFlux 候选公开训练包导出

```sh
.venv/bin/python -m rolo.export_public "$batch" "$out" --slug ledger-formula-repair --version 0.1.0
```

需要先完成审核并具备训练 / 再分发授权；fixture 批次需 `--allow-fixture`。

### 6. Memory 会话（独立可选）

```sh
.venv/bin/python -m rolo.memory.collect "$batch"
.venv/bin/python -m rolo.memory.bundle "$batch" --key "$batch.pub" --seal --tokenizer-dir artifacts/models/teacher
```

详见 `docs/memory.md`。

## 配置文件

SkillFlux 相关的硬编码值已外置到 **`config/skillflux.json`**：

- `profile_id`（`qwen3-4b-lora`）、`base_model`（`Qwen/Qwen3-4B-Instruct-2507`）
- `catalog_url` / `trace_url` / `dataset_url`（skillflux.app 各 URL 模板）
- `cards`：5 张 skill 卡（diagnosing-bugs、tdd、xlsx、frontend-design、webapp-testing）的双语标题 / 能力 / 任务描述

读取逻辑在 `rolo/skillflux_config.py`：**配置文件存在则读取（缺项回退内置默认），不存在则完全使用内置默认值**。内置默认与配置文件内容逐字一致，因此删除或修改该文件不影响核心路径，只影响上述可选导出流程的取值。使用方：`rolo/export_public.py`、`rolo/production/release.py`、`rolo/production/huggingface.py`、`rolo/production/verify_release.py`。
"""Produce a local SkillFlux v2 overlay from reviewed, replayed attempts. Never deploy."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import yaml

from ..checks import require
from ..sandbox import FILE_TOOL
from ..storage import canonical, digest, lines, read, write
from .browser import BROWSER_SCRIPT
from .workbook import BOOK_SCRIPT
from .examples import case_files, provenance, timestamp, zip_bytes
from .judge import effective_check
from .huggingface import mirror
from .privacy import check_text
from .review import fingerprint
from .selftest import add_selftest
from .verify_release import verify
from .session import OPEN_PAGE, guides

HERE = Path(__file__).resolve().parent
PROFILE = "qwen3-4b-lora"
CATALOG = "https://skillflux.app/data/v2/"
LICENSE = "CC-BY-4.0"
DEED = "https://creativecommons.org/licenses/by/4.0/"
DEPS = ["transformers==5.27.1", "tokenizers==0.23.3", "torch==2.8.0", "numpy==2.5.5"]


def bi(en, zh):
    return dict(en=en, zh=zh)


CARDS = {
    "diagnosing-bugs": (
        "python-debugging",
        bi("Python · Reproduce a bug and verify the fix", "Python 排错 · 从复现到回归"),
        bi("Regression debugging", "故障复现与修复"),
        bi(
            "Reproduce a failure in a small Python module, change the implementation and run the regression test again.",
            "复现 Python 函数的错误，修改实现，再用同一份回归测试核对修复结果。",
        ),
    ),
    "tdd": (
        "python-test-first",
        bi("Python · Write the failing test first", "Python 测试先行 · 从失败断言到实现"),
        bi("Test-driven development", "测试驱动开发"),
        bi(
            "Write a test against an agreed interface. Observe the failure before implementing the function, then run the test again.",
            "针对约定接口先写测试，确认测试在原始代码上失败，再实现函数并重新运行测试。",
        ),
    ),
    "xlsx": (
        "xlsx-live-formulas",
        bi("Excel · Formulas that survive input changes", "Excel 公式修复 · 改动输入后重算"),
        bi("Spreadsheet formula repair", "工作簿公式修复"),
        bi(
            "Edit a workbook with openpyxl. Check recalculated results on the original data and on changed inputs in LibreOffice Calc.",
            "用 openpyxl 修复工作簿中的目标单元格。通过 LibreOffice Calc 分别对原始输入和变更后的输入重算。",
        ),
    ),
    "frontend-design": (
        "responsive-interface",
        bi("Frontend · Responsive single-page designs", "前端设计 · 自适应单页"),
        bi("Responsive layout", "响应式布局"),
        bi(
            "Build a self-contained HTML page. Check the requested copy, layout and behavior in Chromium at 375 and 1440 pixels.",
            "根据设计要求生成独立 HTML 页面，在 375 和 1440 像素宽的 Chromium 窗口核对文案、布局和交互。",
        ),
    ),
    "webapp-testing": (
        "playwright-browser-checks",
        bi("Playwright · Verify a browser interaction", "Playwright 浏览器实测 · 用截图核对交互"),
        bi("Browser testing", "浏览器交互测试"),
        bi(
            "Interact with a local web page in Chromium, capture the resulting screen and transcribe the visible result. Check both independently.",
            "用 Chromium 操作本地页面，保存最终截图并摘录可见结果。独立执行同一交互，分别核对图像和文字。",
        ),
    ),
}


def clock(t):
    return t.isoformat(timespec="seconds").replace("+00:00", "Z")


def raw(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data if isinstance(data, bytes) else data.encode())


def ndjson(path, rows):
    # SkillFlux requires positive byte counts even for an empty validation split.
    raw(path, b"\n".join(map(canonical, rows)) + b"\n")


def sha(path):
    return digest(path.read_bytes())


TRACKS = ("all", "clean", "self_repaired")


def reviewed(batch, partial=False, *, track="all"):
    require(track in TRACKS, "invalid recovery track")
    sources = guides(batch)
    frozen = read(batch / "frozen.json")
    require(sha(batch / "sources.lock.json") == frozen["source_lock"], "catalog changed")
    queues = {sha(p): p for d in ("prompts", "build/queues") for p in (batch / d).glob("*.jsonl")}
    accepted = defaultdict(list)
    statistics = defaultdict(list)
    unique = set()
    seen = set()
    for planfile in sorted((batch / "runs").glob("*/plan.json")):
        plan = read(planfile)
        root = planfile.parent
        require(plan["catalog_sha256"] == frozen["source_lock"], "changed source lock")
        queue = lines(queues[plan["queue_sha256"]])
        require([r["task_id"] for r in queue] == plan["ids"], "queue order changed")
        saw_interruption = False
        for task in queue:
            uid = task["task_id"]
            require(digest(canonical(task)) == frozen["questions"][uid], "task hash mismatch")
            case = root / uid
            checked = batch / "checked" / root.name / uid
            if not case.exists():
                require(partial or saw_interruption, "missing attempt")
                continue
            interrupted = (case / "interrupted.json").is_file()
            if interrupted:
                saw_interruption = True
                require(not (case / "result.json").exists(), "conflicting terminal states")
                if (case / "task.json").is_file():
                    require(read(case / "task.json") == task, "input or task changed")
                if plan["baseline"]:
                    continue
                category = task["category"]
                require(category in sources and category in CARDS, "unknown source")
                seen.add(uid)
                statistics[category].append(dict(task_id=uid, split=task["split"], reason="interrupted"))
                continue
            if partial and not (checked / "audit.json").is_file():
                continue
            require(read(case / "task.json") == task, "input or task changed")
            if plan["baseline"]:
                continue
            category = task["category"]
            require(category in sources and category in CARDS, "unknown source")
            seen.add(uid)
            row = read(checked / "audit.json")
            result = read(case / "result.json")
            require(
                row["task_id"] == uid == result["task_id"]
                and row["source_run"] == root.name
                and row["category"] == category
                and row["split"] == task["split"]
                and row["plan_sha256"] == digest(canonical(plan))
                and row["check_sha256"] == digest(canonical(effective_check(task)))
                and row["outputs"] is not None,
                "wrong audit",
            )
            statistics[category].append(row)
            if not row["eligible"]:
                continue
            require(
                row["replay_pass"]
                and row["outcome_pass"]
                and row["route_pass"]
                and row["delivered"]
                and not row["baseline"]
                and task["expected"] == category == result["selected"]
                and row["checks"] == row["replay"]["checks"]
                and all(row["checks"].values()),
                "failed evidence",
            )
            decision = batch / "reviews" / root.name / (uid + ".json")
            if partial and not decision.exists():
                continue
            review = read(decision)
            require(
                review["sha256"] == fingerprint(checked) and review["trace_id"] == root.name + "-" + uid,
                "review no longer matches",
            )
            if not review["approved"]:
                row["reason"] = "editorial rejection"
                continue
            is_repaired = bool(row.get("self_repaired", False))
            if (track == "clean" and is_repaired) or (track == "self_repaired" and not is_repaired):
                row["reason"] = "track filtered"
                continue
            sample = read(checked / "sample.json")
            label = read(checked / "supervision.json")
            require(
                sample["task_id"] == uid
                and sample["sample_id"] == label["sample_id"] == "sf-" + uid
                and sample["trace_id"] == review["trace_id"]
                and sample["messages"][1]["content"] == task["prompt"]
                and sample["template_id"] == task["template_id"]
                and sample["split"] == task["split"] in ("train", "validation")
                and sample["view"] == "skill_distilled"
                and not sample["fixture"],
                "sample identity mismatch",
            )
            ids = (uid, task["template_id"], digest(task["prompt"].encode()))
            require(not unique.intersection(ids), "duplicate accepted sample, template or prompt")
            unique.update(ids)
            row["retained"] = True
            accepted[category].append((sample, label, task, row, review, plan))
    require(partial or seen == set(frozen["questions"]), "incomplete batch")
    return accepted, statistics


def identity(path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.exists():
        key = Ed25519PrivateKey.generate()
        raw(path, key.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption()))
        path.chmod(0o600)
    require(not path.is_symlink() and not path.stat().st_mode & 0o077, "unsafe key permissions")
    key = ser.load_pem_private_key(path.read_bytes(), password=None)
    require(isinstance(key, Ed25519PrivateKey), "not an Ed25519 key")
    pub = key.public_key().public_bytes(ser.Encoding.PEM, ser.PublicFormat.SubjectPublicKeyInfo)
    return key, "rolo-" + digest(pub)[:16], pub.decode()


def counts(rows):
    return dict(unique_samples=len(rows), template_count=len({s["template_id"] for s in rows}))


def export_rows(batch, package, rows, source, review_id):
    buckets = defaultdict(list)
    labels = defaultdict(list)
    lineage, verified, details, inputs = [], [], [], []
    for sample, label, task, audit, review, plan in sorted(rows, key=lambda r: r[0]["task_id"]):
        split = sample["split"]
        buckets[split].append(sample)
        labels[split].append(label)
        sid = sample["sample_id"]
        vid = "verify-" + sid
        if split == "train":
            lineage.append(
                dict(
                    sample_id=sid,
                    trace_id=sample["trace_id"],
                    source_id="github-com-" + source["repo"].replace("/", "-"),
                    skill_id=source["repo"].replace("/", "-") + "-" + source["name"],
                    trace_url=None,
                    transformation_version="rolo-replay-v2",
                    verification_id=vid,
                    independent_replay=True,
                    truncated=False,
                )
            )
            verified.append(
                dict(
                    verification_id=vid,
                    originals_public=False,
                    approved=True,
                    summary=bi(
                        "The selected guide reached the teacher. Actions passed independent checks again in a fresh offline container without the guide.",
                        "教师实际收到所选指南。移除指南后，操作在新的离线容器中再次通过独立验收。",
                    ),
                )
            )
        inputs.append(dict(sample_id=sid, files_base64=task["inputs"]))
        files = case_files(batch, sample, label, task, audit, plan, source, review_id)
        detail = json.loads(files["verification.json"])
        require(detail["sample_sha256"] == review["sha256"]["sample.json"], "sample changed since approval")
        details.append(detail)
        raw(package / "cases" / (sid + ".zip"), zip_bytes(files))
    ndjson(package / "evidence/verification.jsonl", verified)
    ndjson(package / "evidence/detail.jsonl", details)
    ndjson(package / "inputs/tasks.jsonl", inputs)
    ndjson(package / "labels/supervision.jsonl", labels["train"])
    ndjson(package / "labels/validation.jsonl", labels["validation"])
    # The preview only references unchanged train rows. Prefer a mix of languages.
    train = buckets["train"]
    require(train, "no approved train samples")
    example = train[0]
    by_language = lambda row: bool(re.search("[一-鿿]", row["messages"][1]["content"]))
    reserve = sorted(train[1:], key=lambda row: by_language(row) == by_language(example))
    buckets["preview"] = [example] + reserve[:2]
    previews = {row["trace_id"] for row in buckets["preview"]}
    for item in lineage:
        if item["trace_id"] in previews:
            item["trace_url"] = f"https://skillflux.app/traces/{item['trace_id']}/"
    ndjson(package / "evidence/lineage.jsonl", lineage)
    splits = {}
    for split in ("train", "validation", "preview"):
        path = "data/" + split + ".jsonl"
        ndjson(package / path, buckets[split])
        splits[split] = dict(paths=[path], **counts(buckets[split]))
    splits["self_test"] = dict(paths=["evaluation/tasks.jsonl"], unique_samples=1, template_count=1)
    languages = sorted({"zh" if by_language(r[0]) else "en" for r in rows})
    tools = sorted({t["function"]["name"] for r in rows for t in r[0]["tools"]})
    return splits, languages, tools


def prepare_profile(package, target, model_dir, python):
    prefix = "profiles/" + PROFILE + "/"
    ref = dict(
        profile_id=PROFILE, base_model=target["base_model"], revision=target["revision"], method="lora"
    )
    profile = dict(
        **ref,
        tokenizer=target["base_model"],
        chat_template="tokenizer_config.json at the pinned ModelScope revision",
        context_limit=8192,
        tool_protocol="OpenAI function calls / Qwen3 chat template",
        hardware="CPU, Apple Silicon (loading only)",
        environment="Python 3.12, macOS arm64",
        dependencies=DEPS,
        output_path="prepared",
        cost_usd=None,
        vram_gb=None,
        duration_minutes=None,
        unknown_reason=bi(
            "Only data loading was checked. No training hardware or cost was measured.",
            "仅验证数据加载，未测量训练资源、耗时或费用。",
        ),
        commands=dict(
            prepare="python scripts/prepare.py --tokenizer-dir tokenizer --out-dir prepared",
            train=None,
            evaluate_base=None,
            reload_and_test=None,
        ),
    )
    write(package / (prefix + "profile.json"), profile)
    write(package / (prefix + "tokenizer.lock.json"), target)
    raw(package / (prefix + "requirements.lock"), "\n".join(DEPS) + "\n")
    recipe = dict(
        method="lora",
        parameters=dict(
            rank=16,
            alpha=32,
            dropout=0.05,
            epochs=3,
            lr=0.0002,
            gradient_accumulation=4,
            batch_size=1,
            seed=42,
        ),
    )
    raw(package / (prefix + "recipe.yaml"), yaml.safe_dump(recipe, sort_keys=False))
    for name in ("prepare.py", "train.py", "loadcheck.py", "evaluate.py"):
        root = HERE.parent / "public_scripts" if name in ("prepare.py", "train.py") else HERE
        raw(package / "scripts" / name, (root / name).read_bytes())
    raw(package / "scripts/replay.py", (HERE / "replay_public.py").read_bytes())
    write(
        package / "runtime/tools.json",
        dict(page=OPEN_PAGE, files=FILE_TOOL, browser=BROWSER_SCRIPT, openpyxl=BOOK_SCRIPT),
    )
    with TemporaryDirectory(prefix="rolo-read-") as scratch:
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        subprocess.run(
            [
                str(python),
                "-I",
                "-B",
                str(package / "scripts/prepare.py"),
                "--tokenizer-dir",
                str(model_dir),
                "--out-dir",
                scratch,
            ],
            env=env,
            check=True,
            timeout=180,
        )
        prepared = read(Path(scratch) / "prepare_report.json")
        result = subprocess.check_output(
            [str(python), "-B", str(package / "scripts/loadcheck.py"), "--prepared-dir", scratch],
            env=env,
            timeout=180,
        )
        loaded = json.loads(result)
    require(loaded["optimizer_steps"] == 0 and not loaded["weights_loaded"], "unexpected training")
    require(
        not prepared["rejected"]
        and prepared["splits"] == {k: r["rows"] for k, r in loaded["splits"].items()}
        and prepared["supervised_tokens"] == sum(r["supervised_tokens"] for r in loaded["splits"].values()),
        "preparation and loader reports disagree",
    )
    write(package / "reports/loader.json", dict(preparation=prepared, reader=loaded))
    ref.update(
        profile_path=prefix + "profile.json",
        recipe_path=prefix + "recipe.yaml",
        report_path="reports/evaluation.json",
        evidence_level="load_verified",
    )
    return ref, loaded


def reports(package, stats, splits, ref, loaded, slug, limitations, batch_id, version):
    prod = [a for a in stats if a["split"] != "control"]
    accepted = sum(a.get("retained", False) for a in prod)
    for split in ("train", "validation"):
        require(loaded["splits"][split]["rows"] == splits[split]["unique_samples"], "lost rows")
    require(
        accepted == sum(splits[k]["unique_samples"] for k in ("train", "validation")), "selection mismatch"
    )
    rejected = Counter()
    for row in prod:
        if row.get("retained"):
            continue
        if row.get("reason") == "interrupted":
            reason = "interrupted"
        elif not row.get("outcome_pass"):
            reason = "outcome not verified"
        elif not row.get("route_pass"):
            reason = "incorrect routing"
        elif row.get("reason") == "editorial rejection":
            reason = "editorial rejection"
        elif row.get("reason") == "track filtered":
            reason = "filtered by recovery track"
        else:
            reason = "incomplete, unreviewed or not independently reproducible"
        rejected[reason] += 1
    annotated_recovery = any("self_repaired" in row for row in prod)
    natural_recoveries = sum(bool(row.get("retained") and row.get("self_repaired")) for row in prod)
    missing = (
        []
        if annotated_recovery
        else ["Natural recovery was not annotated. The count only includes confirmed annotations."]
    )
    if not splits["validation"]["unique_samples"]:
        missing.append("No retained validation example. The validation split has zero rows.")
    quality = dict(
        runs=len(prod),
        graded=sum(bool(row.get("checks")) for row in prod),
        passed=sum(row.get("outcome_pass", False) for row in prod),
        rejected=len(prod) - accepted,
        eligible_train=splits["train"]["unique_samples"],
        supervised_tokens={PROFILE: loaded["splits"]["train"]["supervised_tokens"]},
        natural_recoveries=natural_recoveries,
        synthetic_fraction=1.0,
        rejection_reasons=[f"{n} × {r}" for r, n in sorted(rejected.items())],
        batches=[batch_id],
        missing=missing,
        deduplication=bi(
            "One reviewed trace per task, template and prompt. Attempts include retries and exclude negative controls.",
            "按任务、模板和请求去重，各保留一条审核通过的轨迹。尝试数包含重试，排除负控。",
        ),
    )
    write(package / "reports/quality.json", quality)
    report = {k: ref[k] for k in ("profile_id", "base_model", "revision", "method")}
    report.update(
        experiment_id=batch_id + "-" + slug,
        dataset_id=slug + "@" + version,
        data_sha256=sha(package / "data/train.jsonl"),
        profile_sha256=sha(package / ref["profile_path"]),
        recipe_sha256=sha(package / ref["recipe_path"]),
        evaluation_scope="none",
        approved=True,
        load_verified=True,
        updated=False,
        saved=False,
        reloaded=False,
        self_tested=False,
        without_original_skill=True,
        independent_replay=True,
        conclusion="unmeasured",
        limitations=limitations,
        metrics=None,
    )
    write(package / ref["report_path"], report)


def describe(
    package,
    batch,
    rows,
    source,
    target,
    slug,
    title,
    capability,
    task,
    languages,
    splits,
    review_id,
    version,
):
    license_path = batch / source["license_path"]
    raw(package / "licenses/upstream.txt", license_path.read_bytes())
    terms = source["license"]
    origin = f"https://github.com/{source['repo']}/tree/{source['revision']}/{source['root']}"
    citation = f"ROLO / SkillFlux, {slug} v{version}"
    page = f"https://skillflux.app/datasets/{slug}/{version}/"
    summary = bi(
        f"Original data by ROLO / SkillFlux under CC BY 4.0. The upstream guide retains {terms}.",
        f"本批自制数据署名 ROLO / SkillFlux，按 CC BY 4.0 分发。上游指南保留 {terms} 许可。",
    )
    raw(
        package / "LICENSE",
        f"""Original data © 2026 ROLO / SkillFlux
{citation}
{page}
Creative Commons Attribution 4.0 International (CC BY 4.0)
{DEED}
Credit the creator, link to this license and indicate modifications.

The license applies to the original dataset. It does not relicense software, models
or third-party materials. Upstream guide source and license retained for provenance:
{origin}
{terms} — see licenses/upstream.txt. Model references are listed in evidence/sources.json.
No model weights or guide contents are distributed.
""",
    )
    teacher = rows[0][3]["teacher"]
    require(all(r[3]["teacher"] == teacher for r in rows), "mixed teacher receipts")
    dates = sorted({timestamp(r[3])[:10] for r in rows})
    reported = teacher["reported_model"]
    write(
        package / "evidence/sources.json",
        dict(
            origin=provenance(batch, source),
            dates_utc=dates,
            teacher=teacher,
            review_ref=review_id,
            target=dict(base_model=target["base_model"], revision=target["revision"], license="Apache-2.0"),
            attribution=citation,
            license_url=DEED,
            guide_included=False,
            model_weights_included=False,
        ),
    )
    n = splits["train"]["unique_samples"]
    v = splits["validation"]["unique_samples"]
    description = bi(
        f"{n} training and {v} validation examples. {teacher['provider']} · requested {teacher['id']}, "
        f"reported {reported or 'unknown'}. UTC {dates[0]} to {dates[-1]}. The teacher selected "
        f"{source['name']} and used real tools on authored tasks. The recorded actions passed replay without the guide.",
        f"{n} 条训练样本，{v} 条验证样本。服务商 {teacher['provider']}，请求模型 {teacher['id']}，"
        f"服务返回 {reported or '未知'}。采集日期为 UTC {dates[0]} 至 {dates[-1]}。"
        f"教师从候选中选择 {source['name']}，在自制任务上实际调用工具，移除指南后动作可重放。",
    )
    caveat = bi(
        "Small, success-selected synthetic task set. Replay checks recorded actions. Loading checks tokenization and tensors only. No fine-tuning or learning gains were measured.",
        "小规模自制任务，仅收录成功样本。复跑针对记录的操作。已验证分词与张量加载，未进行微调，无法据此判断学习收益。",
    )
    write(
        package / "dataset_card.json",
        dict(
            title=title,
            capabilities=[dict(capability_id=slug, name=capability)],
            task_types=[source["name"]],
            languages=languages,
            description=description,
            task=task,
            limitations=caveat,
        ),
    )
    browser = source["name"] in ("frontend-design", "webapp-testing")
    image = "rolo-batch:1" if browser else "rolo-p0:1"
    raw(package / "runtime/Dockerfile", (HERE.parents[1] / "sandbox/Dockerfile").read_bytes())
    commands = "docker build -t rolo-p0:1 -f runtime/Dockerfile runtime"
    if browser:
        raw(
            package / "runtime/production.Dockerfile",
            (HERE.parents[1] / "sandbox/production.Dockerfile").read_bytes(),
        )
        commands += "\ndocker build -t rolo-batch:1 -f runtime/production.Dockerfile runtime"
    raw(
        package / "README.md",
        f"""# {title["zh"]}

{task["zh"]}

{description["zh"]} {caveat["zh"]}

## {title["en"]}

{task["en"]}

{description["en"]} {caveat["en"]}

## 文件与口径 / Reading the files

- data/train.jsonl and data/validation.jsonl contain disjoint tasks. The preview repeats train examples.
- cases/<sample_id>.zip contains the inputs, final deliverables, checks, guide provenance and detached session trace.
- The target {target["base_model"]} is a tokenizer used to check loading. It did not generate these examples.
- inputs/tasks.jsonl joins sample_id to original task files encoded in Base64. Generated code is untrusted. Run it only in an isolated environment.
- labels/supervision.jsonl covers training examples. labels/validation.jsonl covers validation. Tool results, user messages, failed calls and unverified final replies carry no loss.
- evidence/detail.jsonl records original and replay checks. Timestamps inside spreadsheets can change. Formulas and recalculated values are checked separately.
- reports/quality.json counts positive attempts including retries. Passed counts outcomes before routing, replay and editorial checks. Rejected counts attempts absent from both splits. Controls are excluded. These are authored tasks. No natural recovery annotations were collected.
- reports/loader.json is the CPU loading record. The profile and training script are references only. No training command is endorsed.

## 验证加载 / Check loading

Use Python 3.12. From https://modelscope.cn/models/{target["base_model"]} revision {target["revision"]}, place the seven files listed in profiles/{PROFILE}/tokenizer.lock.json in a clean tokenizer directory. No weights are needed. The hashes are checked before tokenization.

~~~sh
python -m pip install -r profiles/{PROFILE}/requirements.lock
python scripts/prepare.py --tokenizer-dir tokenizer --out-dir prepared
python scripts/loadcheck.py --prepared-dir prepared
~~~

## 工具重放与独立练习 / Replay and separate exercise

Build the evaluation environment with Docker. The exercise is disjoint from both data splits. Supply your own solution in submission after extracting the task. The evaluator checks files only. It cannot certify the order of your actions. Browser screenshots are sensitive to Chromium and font versions.

~~~sh
{commands}
python scripts/replay.py --image {image}
python scripts/evaluate.py --extract submission
# Complete the printed task before the next command.
python scripts/evaluate.py --submission submission --image {image}
~~~

工具重放会在断网、无宿主目录挂载的新容器中逐条执行已记录的调用。先核验包的签名和文件摘要。重放核对反馈与产物，不调用模型。独立练习另有输入和评分程序。

Replay checks tool feedback and file hashes without the original guide, an API key or a model. It ignores unittest timing and spreadsheet container timestamps. Use --sample-id to check one record. Verify the signature and file hashes before running any scripts.

## 署名 / Attribution

{citation} · [CC BY 4.0]({DEED}). {summary["zh"]}

[Upstream {source["name"]}]({origin}) · {terms}. See LICENSE, licenses/upstream.txt and evidence/sources.json.
""",
    )
    return summary, caveat


def inventory(package, url):
    media = {
        ".json": "application/json",
        ".jsonl": "application/x-ndjson",
        ".py": "text/x-python",
        ".md": "text/markdown",
        ".yaml": "text/yaml",
        ".zip": "application/octet-stream",
    }
    files = []
    for path in sorted(package.rglob("*")):
        require(not path.is_symlink(), "symlink in public export")
        if not path.is_file():
            continue
        name = path.relative_to(package).as_posix()
        body = path.read_bytes()
        check_text(body)
        require(0 < len(body) <= 24 * 1024 * 1024, "unexpected public bytes")
        files.append(
            dict(
                path=name,
                url=url + name,
                bytes=len(body),
                sha256=digest(body),
                authorized=True,
                role=name.split("/")[0] if "/" in name else "documentation",
                media_type=media.get(path.suffix, "text/plain"),
            )
        )
    return files


def export(args):
    require(args.authorized_cc_by, "distribution authorization required")
    version = args.version
    require(
        len(version) <= 48 and re.fullmatch(r"(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}", version),
        "use a numeric release version such as 0.1.0",
    )
    batch = args.batch.resolve()
    target = read(batch / "target.lock.json")
    accepted, stats = reviewed(batch, args.partial, track=getattr(args, "track", "all"))
    require(accepted, "no reviewed examples")
    catalog = {r["name"]: r for r in read(batch / "sources.lock.json")}
    key, key_id, pub = identity(args.key)
    now = datetime.now(timezone.utc)
    stamp = clock(now)
    valid = clock(now + timedelta(days=365))
    entries = []
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    data = args.out / "web/data"
    for name in sorted(accepted):
        rows = accepted[name]
        if not any(r[0]["split"] == "train" for r in rows):
            continue
        slug, title, capability, task = CARDS[name]
        source = catalog[name]
        review_id = (
            batch.name
            + "-"
            + slug
            + "-"
            + digest(canonical(sorted(r[4]["sha256"]["sample.json"] for r in rows)))[:12]
        )
        package = data / "training" / slug / version
        url = CATALOG + "datasets/" + slug + "/" + version + "/"
        splits, languages, tools = export_rows(batch, package, rows, source, review_id)
        add_selftest(package, name)
        ref, loaded = prepare_profile(package, target, args.tokenizer, args.reader_python)
        summary, caveat = describe(
            package,
            batch,
            rows,
            source,
            target,
            slug,
            title,
            capability,
            task,
            languages,
            splits,
            review_id,
            version,
        )
        reports(package, stats[name], splits, ref, loaded, slug, caveat, batch.name, version)
        web = name in ("frontend-design", "webapp-testing")
        grade_deps = ["Docker", "Python 3"]
        if web:
            grade_deps += ["Playwright 1.55.0", "Chromium", "WenQuanYi Zen Hei"]
        if name == "xlsx":
            grade_deps += ["openpyxl", "LibreOffice Calc"]
        licenses = [
            f"{target['base_model']} tokenizer (Apache-2.0, loading only)",
            f"{name} ({source['license']})",
            "PyTorch (BSD-3-Clause)",
            "Transformers and tokenizers (Apache-2.0)",
            "NumPy (BSD-3-Clause)",
        ]
        if web:
            licenses += ["Playwright (Apache-2.0)", "Chromium (BSD and third-party notices)"]
        if name == "xlsx":
            licenses += ["openpyxl (MIT)", "LibreOffice (MPL-2.0)"]
        manifest = dict(
            schema_version=2,
            slug=slug,
            version=version,
            published_at=stamp,
            data_mode="production",
            view="skill_distilled",
            requires_original_skill=False,
            license=LICENSE,
            allowed_uses=dict(training=True, evaluation=True, commercial=True, redistribution=True),
            required_tools=tools,
            runtime_dependencies=["Python 3.12", *DEPS],
            grading_dependencies=grade_deps,
            dependency_licenses=licenses,
            license_summary=summary,
            splits=splits,
            profiles=[ref],
            default_profile_id=PROFILE,
            files=inventory(package, url),
            signing_key_id=key_id,
            signature_url=url + "manifest.sig",
            catalog_url=CATALOG + "catalog.json",
            changelog=bi(
                "Reviewed examples with offline replay and CPU loading verified.",
                "已审核样例，已验证离线工具重放和 CPU 加载。",
            ),
        )
        write(package / "manifest.json", manifest)
        payload = (package / "manifest.json").read_bytes()
        sig = key.sign(payload)
        key.public_key().verify(sig, payload)
        raw(package / "manifest.sig", sig)
        entries.append(
            dict(
                slug=slug,
                version=version,
                review_status="approved",
                review_ref=review_id,
                public_scope="public",
                status="published",
                manifest_sha256=digest(payload),
                distribution_authorized=True,
                valid_until=valid,
            )
        )
    require(entries, "no reviewed train examples")
    if args.partial:
        return
    write(data / "training/registry.json", dict(schema_version=2, generated_at=stamp, datasets=entries))
    write(
        data / "training-trust.json",
        dict(
            keys=[dict(id=key_id, public_key=pub, valid_from=stamp, valid_until=valid, revoked=False)],
            origins=[],
        ),
    )
    seal(args.out, key, pub)


def seal(root, key, pub):
    archive = root.parent / (root.name + ".zip")
    public = archive.with_suffix(".pub")
    raw(public, pub)
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=9) as z:
        for path in sorted((root / "web/data").rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(root).as_posix())
    raw(archive.with_suffix(".zip.sig"), key.sign(archive.read_bytes()))
    report = verify(archive, public, sha(public))
    mirror(archive, root / "huggingface")
    print(json.dumps(report, indent=2))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--reader-python", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", required=True, help="Dataset version, for example 0.1.0")
    parser.add_argument(
        "--track",
        choices=TRACKS,
        default="all",
        help="Filter approved examples by recovery track (all, clean, or self_repaired)",
    )
    parser.add_argument("--partial", action="store_true", help="temporary validation only, no archive")
    parser.add_argument(
        "--authorized-cc-by",
        action="store_true",
        required=True,
        help="confirm CC BY 4.0 distribution and rights for all declared uses, including model outputs",
    )
    args = parser.parse_args()
    require(
        not args.key.resolve().is_relative_to(args.out.resolve()),
        "signing key must stay outside the export",
    )
    export(args)


if __name__ == "__main__":
    main()

"""Create a private review packet without approval, license grants, training or uploads."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ..checks import require
from ..storage import canonical, digest, lines, read
from .examples import case_files, verify_case, zip_bytes
from .privacy import check_text
from .session import guides


def attempts(batch, tasks):
    for case in sorted((batch / "runs").glob("*/*/task.json")):
        folder = case.parent
        if folder.name not in tasks:
            continue
        plan = read(folder.parent / "plan.json")
        path = folder / "requests.jsonl"
        requests = lines(path) if path.exists() else []
        interrupted = (folder / "interrupted.json").is_file()
        yield dict(
            run=folder.parent.name,
            task_id=folder.name,
            baseline=plan["baseline"],
            requested_model=plan["teacher"]["id"],
            protocol=plan["teacher"]["protocol"],
            state="interrupted"
            if interrupted
            else "completed"
            if (folder / "result.json").exists()
            else "unfinished",
            completed_responses=len(requests),
            dispatches=len(lines(folder / "dispatch.jsonl")) if (folder / "dispatch.jsonl").exists() else 0,
        )


def preview(batch, run, out):
    require(
        run.isidentifier() and not out.exists() and not out.is_symlink(), "invalid run or output exists"
    )
    guides(batch)
    frozen = read(batch / "frozen.json")
    catalog = {r["name"]: r for r in read(batch / "sources.lock.json")}
    root = batch / "runs" / run
    plan = read(root / "plan.json")
    require(
        digest((batch / "sources.lock.json").read_bytes())
        == frozen["source_lock"]
        == plan["catalog_sha256"],
        "catalog changed",
    )
    package, listing, traces = {}, [], []
    for uid in plan["ids"]:
        require(uid in frozen["questions"] and uid.replace("-", "").isalnum(), "invalid task")
        checked = batch / "checked" / run / uid
        if not (checked / "audit.json").is_file():
            require((root / uid / "interrupted.json").is_file(), "missing audit")
            continue
        row = read(checked / "audit.json")
        if not row["eligible"]:
            continue
        task = read(root / uid / "task.json")
        require(
            digest(canonical(task)) == frozen["questions"][uid] and row["source_run"] == run,
            "changed pilot task or run",
        )
        sample = read(checked / "sample.json")
        label = read(checked / "supervision.json")
        files = case_files(batch, sample, label, task, row, plan, catalog[task["expected"]])
        detail = json.loads(files["verification.json"])
        packet = zip_bytes(files)
        verify_case(packet, sample, label, task["inputs"], detail)
        sid = sample["sample_id"]
        package["cases/" + sid + ".zip"] = packet
        listing.append(
            dict(
                sample_id=sid,
                task=task["prompt"],
                split=task["split"],
                teacher=row["teacher"],
                path="cases/" + sid + ".zip",
                sha256=digest(packet),
                metrics=detail["metrics"],
                checks_passed=len(detail["checks"]),
                replay_passed=True,
            )
        )
        traces.append(sample)
    require(listing, "no eligible examples")
    history = list(attempts(batch, set(plan["ids"])))
    package["attempts.jsonl"] = b"".join(canonical(r) + b"\n" for r in history)
    package["samples.jsonl"] = b"".join(canonical(r) + b"\n" for r in traces)
    package["index.json"] = (
        canonical(
            dict(
                status="pending_review",
                distribution_authorized=False,
                training_performed=False,
                samples=listing,
            )
        )
        + b"\n"
    )
    header = [
        "# ROLO · 本地审核样例",
        "",
        "仅供内部核对，尚未授权分发。未训练模型。分区是题库预先指定的用途。",
        "轨迹省略选择环节和指南正文。临时下载链接已换为文件名。原始记录留在采集端。",
        "解开每题的 ZIP 后可查看 input/ 原件、output/ 成品、task.json 规则、trajectory.jsonl 轨迹与 "
        "verification.json 验收结果。生成的代码和网页只在隔离环境中打开。",
        "移除指南后的重放只复核已记录的动作，不能衡量指南带来的效果。",
        "attempts.jsonl 包含这些题的尝试历史，中断请求可能缺失用量。",
        "",
        "| 样例 | 分区 | 提供方 | 请求模型 | 服务返回 | 通过检查 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in listing:
        t = item["teacher"]
        header.append(
            f"| [{item['sample_id']}]({item['path']}) | {item['split']} | {t['provider']} | "
            f"{t['id']} | {t['reported_model'] or '未知'} | {item['checks_passed']} |"
        )
    package["README.md"] = ("\n".join(header) + "\n").encode()
    package["SHA256SUMS"] = "".join(f"{digest(v)}  {k}\n" for k, v in sorted(package.items())).encode()
    for data in package.values():
        check_text(data)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "review"
        for name, data in package.items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        archive = root / "review.zip"
        archive.write_bytes(zip_bytes(package))
        with ZipFile(archive) as z:
            require({n: z.read(n) for n in z.namelist()} == package, "private packet failed readback")
        root.rename(out)
    return out / "review.zip"


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(preview(args.batch, args.run, args.out))


if __name__ == "__main__":
    main()

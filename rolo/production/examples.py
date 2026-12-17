"""One portable case per verified attempt. Only declared input files and deliverables may leave the sandbox."""

from datetime import datetime, timezone
from io import BytesIO
import json
import re
from zipfile import ZipFile, ZIP_DEFLATED

from ..checks import require
from ..storage import Evidence, canonical, digest, lines, read
from .audit import teacher_receipt
from .judge import effective_check
from .privacy import check_file
from .replay_public import sheet_hash
from .session import decode_files, files_at

# A final workspace can also contain scratch files. Never export it recursively.
FILES = {
    "workbook": ({"input.xlsx"}, {"fixed.xlsx"}),
    "python": ({"app.py", "test_app.py"}, {"app.py", "test_app.py"}),
    "design": (set(), {"index.html"}),
    "browser": ({"index.html"}, {"proof.png", "result.txt"}),
}


def timestamp(row):
    return (
        datetime.fromtimestamp(row["first_request_ns"] / 1e9, timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def provenance(batch, source):
    fields = {k: source[k] for k in ("name", "repo", "revision", "root", "license")}
    fields.update(
        url=f"https://github.com/{source['repo']}/tree/{source['revision']}/{source['root']}",
        license_sha256=digest((batch / source["license_path"]).read_bytes()),
        guide_sha256=digest((batch / "skills" / source["name"] / "SKILL.md").read_bytes()),
    )
    return fields


def trajectory(sample, teacher):
    """Hugging Face Session Trace Simple Format, with only the detached, model-visible task."""
    records = [
        dict(
            type="session",
            harness="rolo",
            id=sample["trace_id"],
            name=sample["messages"][1]["content"],
            sample_id=sample["sample_id"],
            view=sample["view"],
            teacher=teacher,
        )
    ]
    calls, results = [], []
    for m in sample["messages"]:
        message = dict(role=m["role"], content=m.get("content") or "")
        require(
            message["role"] in ("system", "user", "assistant", "tool")
            and isinstance(message["content"], str),
            "invalid message",
        )
        if m["role"] == "assistant":
            if teacher["reported_model"]:
                message["model"] = teacher["reported_model"]
            if m.get("tool_calls"):
                message["toolCalls"] = []
                for call in m["tool_calls"]:
                    fn = call["function"]
                    calls.append(call["id"])
                    message["toolCalls"].append(
                        dict(
                            id=call["id"],
                            function=dict(name=fn["name"], arguments=canonical(fn["arguments"]).decode()),
                        )
                    )
        elif m["role"] == "tool":
            results.append(m["tool_call_id"])
            require(results == calls[: len(results)], "out-of-order tool result")
            message["toolCallId"] = m["tool_call_id"]
        records.append(dict(type="message", message=message))
    require(calls and len(set(calls)) == len(calls) and results == calls, "unmatched tool results")
    return b"".join(canonical(r) + b"\n" for r in records)


def case_files(batch, sample, label, task, audit, plan, source, review_id=None):
    sid = sample["sample_id"]
    uid = task["task_id"]
    require(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,90}", uid)
        and audit["task_id"] == sample["task_id"] == uid
        and sample["split"] == task["split"] == audit["split"]
        and sample["template_id"] == task["template_id"]
        and sample["view"] == "skill_distilled"
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", sample["trace_id"])
        and sid == label["sample_id"] == "sf-" + uid
        and task["expected"] == source["name"] == audit["selected"]
        and sample["messages"][1]["content"] == task["prompt"]
        and sample["trace_id"] == audit["source_run"] + "-" + uid
        and audit["eligible"]
        and not audit["baseline"]
        and not sample["fixture"]
        and audit["delivered"]
        and audit["route_pass"]
        and audit["outcome_pass"]
        and audit["replay_pass"]
        and audit["checks"] == audit["replay"]["checks"]
        and audit["checks"]
        and all(audit["checks"].values()),
        "invalid example",
    )
    folder = batch / "runs" / audit["source_run"] / uid
    store = Evidence(folder)
    reqs = lines(folder / "requests.jsonl")
    check = effective_check(task)
    require(
        digest(canonical(plan)) == audit["plan_sha256"]
        and len(reqs) == audit["requests"]
        and reqs[0]["started_ns"] == audit["first_request_ns"]
        and teacher_receipt(store, reqs, plan["teacher"]) == audit["teacher"]
        and digest(canonical(check)) == audit["check_sha256"],
        "changed case evidence",
    )
    final = files_at(store, read(folder / "result.json")["final"])
    require({n: digest(v) for n, v in final.items()} == audit["outputs"], "final output hash drift")
    inputs = decode_files(task["inputs"])
    allowed, outputs = FILES[check["type"]]
    require(inputs.keys() <= allowed and outputs <= final.keys(), "unexpected input or missing output")
    detail = dict(
        sample_id=sid,
        trace_id=sample["trace_id"],
        split=sample["split"],
        review_ref=review_id,
        teacher=audit["teacher"],
        captured_at=timestamp(audit),
        generation_seed=None,
        routing_seed=task["seed"],
        guide=source["name"],
        origin=provenance(batch, source),
        route_correct=True,
        delivered=True,
        checks=audit["checks"],
        check_sha256=audit["check_sha256"],
        replay_checks=audit["replay"]["checks"],
        input_sha256=digest(canonical(task["inputs"])),
        sample_sha256=digest(canonical(sample) + b"\n"),
        workbook_hash=sheet_hash(final["fixed.xlsx"]) if "fixed.xlsx" in outputs else None,
        output_sha256=audit["outputs"],
        replay_sha256=audit["replay"]["files"],
        image=plan["web" if task.get("web") else "image"],
        metrics={
            k: audit[k]
            for k in (
                "requests",
                "actions",
                "elapsed_ms",
                "prompt_tokens",
                "completion_tokens",
                "cached_tokens",
                "cache_write_tokens",
                "reasoning_tokens",
            )
        },
        terminal_link_normalized=audit["terminal_link_normalized"],
    )
    brief = dict(
        task_id=uid,
        template_id=task["template_id"],
        prompt=task["prompt"],
        check=check,
        tools=sample["tools"],
    )
    notice = (
        "Local review only. Distribution has not been authorized."
        if not review_id
        else "ROLO / SkillFlux. Original data licensed CC BY 4.0. https://creativecommons.org/licenses/by/4.0/"
    )
    files = {
        "task.json": canonical(brief) + b"\n",
        "verification.json": canonical(detail) + b"\n",
        "sample.json": canonical(sample) + b"\n",
        "supervision.json": canonical(label) + b"\n",
        "trajectory.jsonl": trajectory(sample, audit["teacher"]),
        "upstream.txt": (batch / source["license_path"]).read_bytes(),
        "README.md": (
            f"# {uid}\n\n{notice}\n\n{task['prompt']}\n\n"
            f"Provider: {audit['teacher']['provider']}. Requested: {audit['teacher']['id']}. "
            f"Reported: {audit['teacher']['reported_model'] or 'unknown'}. UTC: {timestamp(audit)}.\n\n"
            "See task.json for the checks, output/ for the deliverables and verification.json for the results. "
            "The trajectory omits guide selection and guide contents. Workbook sandbox links are replaced "
            "with the file name. Replay verifies the recorded actions only. Treat all generated files as untrusted.\n\n"
            f"Upstream guide: {detail['origin']['url']} ({source['license']}). See upstream.txt.\n"
        ).encode(),
        **{"input/" + n: b for n, b in inputs.items()},
        **{"output/" + n: final[n] for n in outputs},
    }
    for name, data in files.items():
        check_file(name, data)
    return files


def zip_bytes(files):
    buf = BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as z:
        for name in sorted(files):
            z.writestr(name, files[name])
    return buf.getvalue()


def verify_case(data, sample, label, inputs, detail):
    """Join a case to its public dataset files without extracting attacker-controlled paths."""
    with ZipFile(BytesIO(data)) as z:
        names = z.namelist()
        require(
            len(names) == len(set(names)) and sum(i.file_size for i in z.infolist()) <= 24 * 1024**2,
            "oversized or ambiguous case",
        )
        brief = json.loads(z.read("task.json"))
        allowed, outputs = FILES[brief["check"]["type"]]
        expected = {
            "README.md",
            "trajectory.jsonl",
            "verification.json",
            "task.json",
            "sample.json",
            "supervision.json",
            "upstream.txt",
        }
        expected.update("output/" + n for n in outputs)
        expected.update("input/" + n for n in inputs)
        require(set(names) == expected and inputs.keys() <= allowed, "unknown case member")
        require(
            z.read("sample.json") == canonical(sample) + b"\n"
            and z.read("supervision.json") == canonical(label) + b"\n"
            and digest(z.read("sample.json")) == detail["sample_sha256"]
            and digest(z.read("upstream.txt")) == detail["origin"]["license_sha256"]
            and digest(canonical(inputs)) == detail["input_sha256"]
            and digest(canonical(brief["check"])) == detail["check_sha256"]
            and brief["task_id"] == sample["task_id"]
            and brief["template_id"] == sample["template_id"]
            and brief["prompt"] == sample["messages"][1]["content"]
            and brief["tools"] == sample["tools"]
            and z.read("trajectory.jsonl") == trajectory(sample, detail["teacher"])
            and json.loads(z.read("verification.json")) == detail
            and detail["checks"] == detail["replay_checks"]
            and all(detail["checks"].values()),
            "case provenance differs",
        )
        for name, body in decode_files(inputs).items():
            require(z.read("input/" + name) == body, "case input differs")
        for name in outputs:
            require(
                digest(z.read("output/" + name)) == detail["output_sha256"][name], "case output differs"
            )
        for name in names:
            check_file(name, z.read(name))

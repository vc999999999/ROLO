"""Reconcile physical messages, independently grade results and replay without any guide."""

import argparse
import json
import os
from pathlib import Path
import re
import tempfile
import traceback

from ..checks import check_session, checked_tree, require
from ..inference import reported_model
from ..labels import superseded_outputs, targets
from ..responses import completed, request_body, to_sse
from ..storage import Evidence, canonical, digest, read, write
from .judge import effective_check, grade
from .replay_public import sheet_hash
from .privacy import check_text
from .session import Workspace, decode_files, files_at, guides

FORBIDDEN = re.compile(
    r"(?:\b(?:load_skill|SKILL\.md|scripts/recalc\.py|guide/|file://|https?://|localhost|127\.0\.0\.1)"
    r"|/(?:Users|home|private|tmp|var/folders)/|<think>|<\|im_|(?:api[_-]?key|password|secret|token)\s*[:=])",
    re.I,
)


def teacher_receipt(store, reqs, teacher):
    """Keep requested and reported identities separate. No invented seed or usage."""
    reported = set()
    history = []
    for n, row in enumerate(reqs, 1):
        req = json.loads(store.get(row["request_ref"]))
        gen = json.loads(store.get(row["generation_ref"]))
        raw = store.get(row["response_ref"])
        if teacher["protocol"] == "responses":
            native = request_body(req, history)
            response = completed(store.get(row["upstream_response_ref"]))
            require(
                store.get(row["upstream_request_ref"]) == canonical(native) and to_sse(response, n) == raw,
                "Responses wire evidence mismatch",
            )
            history = [*native["input"], *response["output"]]
        else:
            require(
                teacher["protocol"] == "chat-completions-sse" and "upstream_request_ref" not in row,
                "unexpected teacher protocol",
            )
        served = reported_model(raw)
        require(
            gen["remote"] is True
            and gen["turn"] == n
            and gen["model"] == req["model"] == teacher["id"]
            and gen["reported_model"] == served,
            "teacher receipt mismatch",
        )
        if teacher["expected_model"]:
            require(teacher["expected_model"] == served, "unconfirmed model")
        reported.add(served)
    require(len(reported) == 1, "response model changed between turns")
    return dict(teacher, reported_model=reported.pop())


def token_total(reqs, field, group=None):
    usage = [(r["usage"] or {}) for r in reqs]
    if group:
        usage = [entry.get(group) or {} for entry in usage]
    counts = [entry.get(field) for entry in usage]
    return sum(counts) if all(type(n) is int and n >= 0 for n in counts) else None


def trace(folder, catalog):
    store = Evidence(folder)
    ctx, task, result = [read(folder / (s + ".json")) for s in ("context", "task", "result")]
    history, _, reqs, steps = check_session(
        store,
        folder.name,
        ctx["system"],
        task["prompt"],
        ctx["tools"],
        ctx["limits"],
        tool_source="sandbox",
        directory=folder,
        final_snapshot=result["final"],
    )
    require(
        task["task_id"] == result["task_id"] == folder.name and ctx["seed"] == task["seed"], "foreign case"
    )
    require(
        files_at(store, read(folder / "initial.json")) == decode_files(task["inputs"]),
        "initial input mismatch",
    )
    selectors = ctx["limits"].get("routing_tools", ["load_skill"])
    selected = [s for s in steps if s["name"] in selectors]
    if not result["baseline"]:
        require(
            len(ctx["candidates"]) == len(catalog) and set(catalog) == set(ctx["candidates"]),
            "bad candidate list",
        )
        actual = {t["name"]: t["description"] for t in ctx["tools"]}
        require(
            all(
                actual.get(name) == desc if name in selectors else f"- {name}: {desc}" in ctx["system"]
                for name, (desc, _) in catalog.items()
            ),
            "catalog drift",
        )
        require(
            not any(files["SKILL.md"].decode() in ctx["system"] for _, files in catalog.values()),
            "guide injected",
        )
    name = selected[0]["name"] if selected else None
    if name == "load_skill":
        name = selected[0]["args"]["name"]
    if name == "skip_skill":
        name = "none"
    require(result["selected"] == (None if name == "none" else name), "selection mismatch")
    if name and name != "none" and selected[0]["exit_code"] == 0:
        s = selected[0]
        content = catalog[name][1]["SKILL.md"]
        require(
            store.get(s["tool_result_ref"])
            == b"Resources are under guide/.\n" + content + ctx.get("reminder", "").encode(),
            "guide bytes differ",
        )
        require(result["delivered"] == bool(s["delivered_in"]), "guide exposure mismatch")
    return store, ctx, task, result, history, reqs, steps


def events(store, steps):
    timeline = []
    for s in steps:
        if s["name"] != "bash":
            continue
        before, after = (files_at(store, s[k]) for k in ("before", "after"))
        timeline.append(
            dict(
                name=s["name"],
                exit=s["exit_code"],
                command=s["args"].get("command", ""),
                feedback=store.get(s["tool_result_ref"]).decode(),
                app_before=before.get("app.py"),
                app_after=after.get("app.py"),
                test_after=after.get("test_app.py"),
            )
        )
    return timeline


def feedback(text):
    return re.sub(r"Ran (\d+) tests? in [0-9.]+s", r"Ran \1 tests", text)


def replay(ctx, task, steps, original, files, reply):
    with tempfile.TemporaryDirectory(prefix="rolo-replay-") as tmp:
        store = Evidence(tmp)
        replay_steps = []
        with Workspace(
            ctx["image"],
            decode_files(task["inputs"]),
            store,
            truncation_mode=ctx["limits"].get("truncation_mode", "tail"),
        ) as box:
            for s in steps:
                entry, observation = box.call(s["call_id"], s["name"], s["args"])
                require(s["exit_code"] == entry["exit_code"], "replay exit status changed")
                require(
                    feedback(observation) == feedback(original.get(s["tool_result_ref"]).decode()),
                    "replay feedback changed",
                )
                replay_steps.append(entry)
            outputs = files_at(store, box.snapshot())
        require(outputs.keys() == files.keys(), "replayed file list differs")
        for name in files:
            if name == "fixed.xlsx":
                require(sheet_hash(outputs[name]) == sheet_hash(files[name]), "replayed workbook differs")
            else:
                require(outputs[name] == files[name], "replayed bytes differ: " + name)
        checks, _ = grade(ctx["image"], task, outputs, events(store, replay_steps), reply)
        require(checks and all(checks.values()), "replay did not pass")
        return dict(checks=checks, files={n: digest(b) for n, b in outputs.items()})


def detach(history, steps, ctx, store):
    messages = [dict(role="system", content=ctx["base"]), history[1]]
    selectors = ctx["limits"].get("routing_tools", ["load_skill"])
    removed = set()
    for m in history[2:]:
        if m["role"] == "tool" and m["tool_call_id"] in removed:
            continue
        msg = {k: v for k, v in m.items() if v is not None}
        if "tool_calls" in msg:
            calls = []
            for c in m["tool_calls"]:
                f = c["function"]
                if f["name"] in selectors:
                    removed.add(c["id"])
                else:
                    calls.append(
                        {**c, "function": dict(name=f["name"], arguments=json.loads(f["arguments"]))}
                    )
            if not calls:
                continue
            msg["tool_calls"] = calls
        messages.append(msg)
    # A sandbox link is local to the provider, and is invalid in a downloaded example.
    # Keep the receipt untouched, display the delivered workbook name in the detached copy.
    terminal = messages[-1]
    if terminal["role"] == "assistant" and terminal.get("content"):
        terminal["content"] = re.sub(
            r"\[[^\]\n]*\]\(sandbox:/mnt/data/fixed\.xlsx\)", "fixed.xlsx", terminal["content"]
        )
    check_text(canonical(messages))
    calls = [s for s in steps if s["name"] not in selectors]
    require(
        calls
        and [c["id"] for m in messages for c in m.get("tool_calls", [])] == [s["call_id"] for s in calls],
        "unmatched or rejected call",
    )
    require(not FORBIDDEN.search(canonical(messages).decode()), "original dependency or sensitive content")
    require(all(s.get("delivered_in") and not s["truncated"] for s in calls), "unobserved result")
    labels, _ = targets(messages, calls, "unverified", superseded=superseded_outputs(store, calls))
    require(labels["target_call_ids"], "no eligible action")
    tools = [dict(type="function", function=t) for t in ctx["tools"] if t["name"] not in selectors]
    return messages, tools, labels, calls


def _is_expected_python_red(task, store, step, old_app):
    if task["check"]["type"] != "python" or step["name"] != "bash":
        return False
    before = files_at(store, step["before"]).get("app.py")
    after = files_at(store, step["after"]).get("app.py")
    if before != old_app or after != old_app:
        return False
    output = store.get(step["tool_result_ref"])
    return any(word in output for word in (b"AssertionError", b"NotImplementedError"))


def audit(folder, out, catalog):
    store, ctx, task, result, history, reqs, steps = trace(folder, catalog)
    frozen = read(folder.parents[2] / "frozen.json")
    plan = read(folder.parent / "plan.json")
    require(frozen["questions"][folder.name] == digest(canonical(task)), "task differs from frozen input")
    require(plan["catalog_sha256"] == frozen["source_lock"] and folder.name in plan["ids"], "plan mismatch")
    require(
        ctx["image"] == plan["web" if task.get("web") else "image"]
        and ctx["model"] == plan["teacher"]["id"]
        and result["baseline"] is plan["baseline"]
        and {k: v for k, v in ctx["limits"].items() if k != "routing_tools"} == plan["limits"],
        "runtime mismatch",
    )
    require(result["requests"] == len(reqs) and result["tools"] == len(steps), "inconsistent action counts")
    for ref in [read(folder / "initial.json")] + [s["after"] for s in steps]:
        checked_tree(store, ref)
    outcome = dict(
        task_id=task["task_id"],
        category=task["category"],
        kind=task["kind"],
        split=task["split"],
        template=task["template_id"],
        expected=task["expected"],
        selected=result["selected"],
        delivered=result["delivered"],
        baseline=result["baseline"],
        source_run=folder.parent.name,
        plan_sha256=digest(canonical(plan)),
        check_sha256=digest(canonical(effective_check(task))),
        requests=len(reqs),
        actions=len(steps),
        elapsed_ms=result["elapsed_ms"],
        teacher=teacher_receipt(store, reqs, plan["teacher"]),
        first_request_ns=reqs[0]["started_ns"],
        first_cached_tokens=((reqs[0]["usage"] or {}).get("prompt_tokens_details") or {}).get(
            "cached_tokens"
        ),
        completion_tokens=token_total(reqs, "completion_tokens"),
        prompt_tokens=token_total(reqs, "prompt_tokens"),
        cached_tokens=token_total(reqs, "cached_tokens", "prompt_tokens_details"),
        cache_write_tokens=token_total(reqs, "cache_write_tokens", "prompt_tokens_details"),
        reasoning_tokens=token_total(reqs, "reasoning_tokens", "completion_tokens_details"),
        outcome_pass=False,
        replay_pass=False,
        eligible=False,
        tool_error_count=0,
        self_repaired=False,
    )
    first_call = next(
        (c["function"]["name"] for r in reqs for c in r["message"].get("tool_calls", [])), None
    )
    selectors = ctx["limits"].get("routing_tools", ["load_skill"])
    route = (
        result["selected"] == task["expected"]
        and result["routed_first"]
        and first_call in selectors
        and (
            result["delivered"]
            if task["expected"]
            else first_call == "skip_skill"
            or (first_call == "load_skill" and steps[0]["args"].get("name") == "none")
        )
    )
    if (
        task["expected"] is None
        and not ctx["limits"].get("router_only_first")
        and "routing_tools" not in ctx["limits"]
    ):
        route = not result["selected"] and first_call not in catalog
    outcome.update(route_pass=route, first_tool=first_call)
    reply = (history[-1].get("content") or "") if history[-1]["role"] == "assistant" else ""
    files = files_at(store, result["final"])
    outcome["outputs"] = {n: digest(b) for n, b in files.items()}
    if not out.exists():
        out.mkdir(parents=True)
    try:
        checks, shots = grade(ctx["image"], task, files, events(store, steps), reply)
        outcome["checks"] = checks
        outcome["outcome_pass"] = bool(checks and all(checks.values()))
        for w, b in shots.items():
            (out / (w + ".png")).write_bytes(b)
        require(outcome["outcome_pass"], "task checks failed")
        require(not result["baseline"], "no-guide control")
        require(route, "routing error")
        require(task["expected"] is not None, "negative control")
        require(
            result["finish"] == "stop" and not any(r.get("parse_error") for r in reqs),
            "unfinished or malformed",
        )
        messages, tools, labels, calls = detach(history, steps, ctx, store)
        outcome["terminal_link_normalized"] = messages[-1].get("content") != reply
        old_app = decode_files(task["inputs"]).get("app.py") if task["check"]["type"] == "python" else None
        tool_error_count = sum(1 for s in calls if s["exit_code"] != 0)
        unplanned_errors = sum(
            1 for s in calls if s["exit_code"] != 0 and not _is_expected_python_red(task, store, s, old_app)
        )
        self_repaired = unplanned_errors > 0
        outcome.update(tool_error_count=tool_error_count, self_repaired=self_repaired)
        replayed = replay(ctx, task, calls, store, files, reply)
        outcome.update(replay_pass=True, replay=replayed)
        uid = "sf-" + task["task_id"]
        sample = dict(
            sample_id=uid,
            trace_id=folder.parent.name + "-" + folder.name,
            task_id=folder.name,
            template_id=task["template_id"],
            split=task["split"],
            view="skill_distilled",
            skill_type="script_augmented"
            if task["category"] in ("xlsx", "webapp-testing")
            else "knowledge_sop",
            fixture=False,
            self_repaired=self_repaired,
            tool_error_count=tool_error_count,
            messages=messages,
            tools=tools,
        )
        write(out / "sample.json", sample)
        write(out / "supervision.json", dict(sample_id=uid, **labels))
        outcome["eligible"] = True
    except (ValueError, RuntimeError, KeyError, TypeError, OSError) as exc:
        outcome["reason"] = str(exc)[:460]
    write(out / "audit.json", outcome)
    return outcome


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("run", nargs="+")
    parser.add_argument("--output", default="checked")
    args = parser.parse_args()
    catalog = guides(args.batch)
    require(
        read(args.batch / "frozen.json")["source_lock"]
        == digest((args.batch / "sources.lock.json").read_bytes()),
        "source lock changed",
    )
    bad = 0
    for name in args.run:
        for result in sorted((args.batch / "runs" / name).glob("*/result.json")):
            case = result.parent
            dest = args.batch / args.output / name / case.name
            if (dest / "audit.json").exists():
                continue
            try:
                row = audit(case, dest, catalog)
                print(
                    case.name,
                    row["selected"],
                    row["outcome_pass"],
                    row["eligible"],
                    row.get("reason", "")[:92],
                    flush=True,
                )
            except Exception:
                traceback.print_exc()
                bad += 1
    if bad:
        raise SystemExit(f"{bad} evidence verification errors")


if __name__ == "__main__":
    main()

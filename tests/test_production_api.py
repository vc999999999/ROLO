"""Exercise the real Pi, sandbox and reader against a loopback-only, scripted SSE endpoint."""

from contextlib import redirect_stderr
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from openpyxl import Workbook, load_workbook

from rolo.capture import decode_response
from rolo.inference import RemoteModel, endpoint, reported_model, sse
from rolo.production.audit import audit
from rolo.production.collect import main
from rolo.production.examples import verify_case, zip_bytes
from rolo.production.preview import preview
from rolo.production.privacy import check_file
from rolo.production.release import export_rows, reviewed
from rolo.production.review import record
from rolo.production.judge import effective_check, grade
from rolo.production.pilot import freeze
from rolo.production.session import decode_files, encode_files, guides
from rolo.storage import canonical, digest, lines, read, write
from rolo.responses import completed

KEY = "fixture-credential-not-for-use"
FORMULA = '=SUMIF(A2:A6,"Charge",B2:B6)-SUMIF(A2:A6,"Refund",B2:B6)'


def book_bytes(book):
    stream = BytesIO()
    book.save(stream)
    return stream.getvalue()


def fixture(root):
    catalog = []
    for name in ("xlsx", "frontend-design", "webapp-testing", "diagnosing-bugs", "tdd"):
        path = "skills/" + name + "/SKILL.md"
        guide = (
            f"---\nname: {name}\ndescription: offline exercise for {name}\n---\nTest instructions only.\n"
        )
        (root / path).parent.mkdir(parents=True)
        (root / path).write_text(guide)
        license_path = "skills/" + name + "/LICENSE.txt"
        (root / license_path).write_text("fixture only")
        catalog.append(
            dict(
                name=name,
                repo="anthropics/skills",
                root="skills/" + name,
                license="Apache-2.0",
                license_path=license_path,
                revision="a" * 40,
                files=[
                    dict(path=path, sha256=digest(guide.encode())),
                    dict(path=license_path, sha256=digest(b"fixture only")),
                ],
            )
        )
    write(root / "sources.lock.json", catalog)
    write(root / "target.lock.json", {})
    book = Workbook()
    ws = book.active
    ws.title = "Expenses"
    for row in [
        ("Type", "Amount"),
        ("Charge", 155),
        ("Refund", 30),
        ("Void", 90),
        ("Charge", 65),
        ("Refund", 10),
        ("Net", "=SUM(B2:B6)"),
    ]:
        ws.append(row)
    ws.row_dimensions[5].hidden = True
    task = dict(
        task_id="job-1",
        template_id="expense-net",
        expected="xlsx",
        category="xlsx",
        kind="direct",
        split="train",
        web=False,
        seed=25,
        prompt="Deduct refunds from charges in B7. Save fixed.xlsx.",
        inputs=encode_files({"input.xlsx": book_bytes(book)}),
        check=dict(
            type="workbook",
            cells={"Expenses!B7": 180},
            changes=[
                [{"Expenses!B2": 175, "Expenses!B4": 360}, {"Expenses!B7": 200}],
                [{"Expenses!B3": 11, "Expenses!B5": 9, "Expenses!B6": 20}, {"Expenses!B7": 133}],
            ],
        ),
    )
    write(root / "prompts/queue.jsonl", task)
    write(
        root / "frozen.json",
        dict(
            questions={"job-1": digest(canonical(task))},
            source_lock=digest((root / "sources.lock.json").read_bytes()),
        ),
    )
    return task


def reply(req, index):
    names = [t["function"]["name"] for t in req["tools"]]
    if "skip_skill" in names:
        call = dict(name="xlsx", arguments={})
    elif not any(
        m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] == "openpyxl"
        for m in req["messages"]
    ):
        call = dict(
            name="openpyxl",
            arguments=dict(
                path="input.xlsx",
                output="fixed.xlsx",
                edits=[dict(sheet="Expenses", cell="B7", value=FORMULA)],
            ),
        )
    else:
        return sse("served-version", index, "fixed.xlsx", None, "stop")
    raw = sse(
        "served-version",
        index,
        "<tool_call>" + json.dumps(call) + "</tool_call>",
        {"completion_tokens": 15, "prompt_tokens": 30},
        "stop",
    )
    # Real providers may include insignificant whitespace in streamed function arguments.
    return raw.replace(b'arguments":"{', b'arguments":"{ ')


class ProductionAPI(unittest.TestCase):
    def test_sensitive_export_blocked_in_text_and_workbooks(self):
        fake = "sk-" + "X" * 36
        with self.assertRaisesRegex(ValueError, "sensitive"):
            check_file("program.py", fake.encode())
        book = Workbook()
        book.active["B3"] = fake
        with self.assertRaisesRegex(ValueError, "sensitive"):
            check_file("input.xlsx", book_bytes(book))
        with self.assertRaisesRegex(ValueError, "sensitive"):
            check_file("details.json", b'"/Users/example/private"')

    def test_stream_and_identity(self):
        raw = sse("actual", 1, "done", None, "stop").replace(b"data: ", b"data:")
        raw = raw.replace(b"data:[DONE]", b'data:{"choices":[],"usage":{"prompt_tokens":8}}\n\ndata:[DONE]')
        self.assertEqual(decode_response(raw)[2], {"prompt_tokens": 8})
        self.assertEqual(reported_model(raw), "actual")
        with self.assertRaises(ValueError):
            reported_model(raw.replace(b"actual", b"other", 1))
        with self.assertRaises(ValueError):
            decode_response(raw.split(b"[DONE]")[0])
        for url in ("http://example.com", "https://example.com?token=x", "https://key@example.com"):
            with self.assertRaises(ValueError):
                RemoteModel("alias", url)
        for payload in (raw, sse("actual", 1, KEY, None, "stop")):
            with endpoint(lambda *_: payload, KEY) as port:
                api = RemoteModel("alias", f"http://127.0.0.1:{port}/v1", KEY, expected_model="wrong")
                with self.assertRaisesRegex(
                    ValueError, "credential" if KEY.encode() in payload else "model"
                ):
                    api(canonical(dict(model="alias", stream=True)), 1)

    def test_configuration_and_subset(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            source = Path(tmp) / "original"
            fixture(source)
            batch = Path(tmp) / "pilot"
            freeze(source, batch, ["job-1"])
            with self.assertRaises(ValueError):
                freeze(source, batch, ["job-1"])
            args = [str(batch), str(batch / "prompts/queue.jsonl"), "--run", "test"]
            main(args + ["--dry-run"])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(args)
            with self.assertRaisesRegex(ValueError, "missing API key"):
                main(
                    args
                    + [
                        "--provider",
                        "test",
                        "--remote-url",
                        "https://example.invalid",
                        "--remote-model",
                        "alias",
                    ]
                )
            self.assertFalse((batch / "runs").exists())

    def test_expense_changes_reject_fixed_positions(self):
        with TemporaryDirectory() as tmp:
            task = fixture(Path(tmp))
            checks = effective_check(task)
            self.assertEqual(len(task["check"]["changes"]), 2)
            self.assertEqual(checks["changes"][2], [{"Expenses!A2": "Refund"}, {"Expenses!B7": -130}])
            files = decode_files(task["inputs"])
            book = load_workbook(BytesIO(files["input.xlsx"]))
            book.active["B7"] = "=B2-B3+B5-B6"
            files["fixed.xlsx"] = book_bytes(book)
            result, _ = grade("rolo-p0:1", task, files, [], "")
            self.assertTrue(all(result[f"calc-{n}-Expenses!B7"] for n in (0, 1, 2)))
            self.assertFalse(result["calc-3-Expenses!B7"])

    def test_responses_requires_terminal_event(self):
        for kind in ("response.output_text.done", "response.failed", "response.incomplete", "error"):
            with self.assertRaises(ValueError):
                completed(b"data: " + canonical(dict(type=kind)) + b"\n\n")

    def test_responses_receipts_and_isolation(self):
        requests = []
        opaque = "opaque-reasoning-ciphertext"

        def handler(path, body):
            self.assertEqual(path, "/v1/responses")
            req = json.loads(body)
            self.assertIs(req["store"], False)
            self.assertEqual(req["max_output_tokens"], 4096)
            self.assertFalse(req["parallel_tool_calls"])
            step = len(requests) % 3
            requests.append(req)
            output = [dict(type="reasoning", encrypted_content=opaque, summary=[])]
            if step == 0:
                self.assertEqual([i["role"] for i in req["input"]], ["developer", "user"])
                self.assertIn("xlsx", [t["name"] for t in req["tools"]])
                output.append(dict(type="function_call", name="xlsx", arguments="{}", call_id="select"))
            else:
                self.assertIn(opaque.encode(), body)
                self.assertEqual(req["input"][-1]["type"], "function_call_output")
                self.assertEqual(req["input"][-1]["call_id"], "select" if step == 1 else "edit")
                self.assertEqual([t["name"] for t in req["tools"]], ["openpyxl"])
                if step == 1:
                    args = dict(
                        path="input.xlsx",
                        output="fixed.xlsx",
                        edits=[dict(sheet="Expenses", cell="B7", value=FORMULA)],
                    )
                    output.append(
                        dict(
                            type="function_call",
                            name="openpyxl",
                            arguments=json.dumps(args),
                            call_id="edit",
                        )
                    )
                else:
                    output.append(
                        dict(
                            type="message",
                            role="assistant",
                            phase="final_answer",
                            content=[dict(type="output_text", text="fixed.xlsx")],
                        )
                    )
            self.assertIs(req["stream"], True)
            result = dict(
                status="completed",
                model="served-version",
                output=output,
                usage=dict(
                    input_tokens=10,
                    output_tokens=9,
                    total_tokens=19,
                    input_tokens_details=dict(cached_tokens=2),
                ),
            )
            return b"data: " + canonical(dict(type="response.completed", response=result)) + b"\n\n"

        with TemporaryDirectory() as tmp, endpoint(handler, KEY) as port:
            batch = Path(tmp)
            fixture(batch)
            env = dict(
                ROLO_REMOTE_API_KEY=KEY,
                ROLO_REMOTE_URL=f"http://127.0.0.1:{port}/v1/responses",
                ROLO_REMOTE_PROTOCOL="responses",
                ROLO_REMOTE_PROVIDER="Test",
                ROLO_REMOTE_MODEL="alias",
                ROLO_EXPECTED_MODEL="served-version",
            )
            with patch.dict(os.environ, env):
                main([str(batch), str(batch / "prompts/queue.jsonl"), "--run", "test"])
            case = batch / "runs/test/job-1"
            checked = batch / "checked/test/job-1"
            row = audit(case, checked, guides(batch))
            self.assertTrue(row["eligible"], row)
            self.assertEqual(row["teacher"]["protocol"], "responses")
            self.assertEqual(
                (row["prompt_tokens"], row["completion_tokens"], row["first_cached_tokens"]), (30, 27, 2)
            )
            self.assertNotIn(opaque, (checked / "sample.json").read_text())
            self.assertNotIn(opaque, (case / "pi-stream.jsonl").read_text())
            self.assertEqual(len(requests), 3)
            self.check_packets(batch, checked, opaque)
            api = RemoteModel("alias", env["ROLO_REMOTE_URL"], KEY, protocol="responses")
            api.history = requests[-1]["input"]
            api(
                canonical(
                    dict(
                        model="alias",
                        stream=True,
                        max_tokens=4096,
                        messages=[dict(role="system", content="new"), dict(role="user", content="new")],
                        tools=[dict(type="function", function=dict(name="xlsx"))],
                    )
                ),
                1,
            )
            self.assertNotIn(opaque.encode(), canonical(requests[-1]))

    def check_packets(self, batch, checked, opaque):
        private = preview(batch, "test", batch / "review")
        with ZipFile(private) as z:
            index = json.loads(z.read("index.json"))
            self.assertFalse(index["distribution_authorized"])
            self.assertEqual(index["status"], "pending_review")
            self.assertNotIn(opaque.encode(), z.read("samples.jsonl"))
            packet = z.read(index["samples"][0]["path"])
        with ZipFile(BytesIO(packet)) as z:
            files = {n: z.read(n) for n in z.namelist()}
        self.assertNotIn(opaque.encode(), b"".join(files.values()))
        detail = json.loads(files["verification.json"])
        self.assertIsNone(detail["generation_seed"])
        self.assertEqual(detail["routing_seed"], 25)
        self.assertIsNone(detail["review_ref"])
        self.assertEqual(detail["teacher"]["reported_model"], "served-version")
        sample = read(checked / "sample.json")
        label = read(checked / "supervision.json")
        inputs = read(batch / "prompts/queue.jsonl")["inputs"]
        for extra in (
            {"output/fixed.xlsx": b"replaced"},
            {"private.txt": b"scratch"},
            {"trajectory.jsonl": b"rewritten"},
        ):
            with self.assertRaises(ValueError):
                verify_case(zip_bytes({**files, **extra}), sample, label, inputs, detail)
        self.assertFalse((batch / "reviews").exists())
        self.assertFalse(reviewed(batch, partial=True)[0])
        record(batch, "test", "job-1", True, "Fixture tests only", "fixture")
        accepted, _ = reviewed(batch)
        pkg = batch / "public"
        export_rows(batch, pkg, accepted["xlsx"], read(batch / "sources.lock.json")[0], "review-fixture")
        self.assertEqual(
            lines(pkg / "evidence/lineage.jsonl")[0]["trace_url"],
            "https://skillflux.app/traces/test-job-1/",
        )
        plan_path = batch / "runs/test/plan.json"
        original = plan_path.read_bytes()
        plan_path.write_bytes(original.replace(b"served-version", b"counterfeit"))
        with self.assertRaisesRegex(ValueError, "wrong audit"):
            reviewed(batch)
        plan_path.write_bytes(original)
        (checked / "sample.json").write_bytes(canonical({**sample, "messages": []}))
        with self.assertRaisesRegex(ValueError, "review no longer matches"):
            reviewed(batch)

    def test_remote_capture_and_audit(self):
        requests = []

        def handler(path, body):
            self.assertEqual(path, "/v1/chat/completions")
            req = json.loads(body)
            requests.append(req)
            return reply(req, len(requests))

        with TemporaryDirectory() as tmp, endpoint(handler, KEY) as port:
            batch = Path(tmp)
            fixture(batch)
            for baseline in (False, True):
                name = "control" if baseline else "teacher"
                requests.clear()
                url = f"http://127.0.0.1:{port}"
                env = dict(
                    ROLO_REMOTE_API_KEY=KEY,
                    ROLO_REMOTE_URL=url,
                    ROLO_REMOTE_MODEL="alias",
                    ROLO_REMOTE_PROTOCOL="chat-completions-sse",
                    ROLO_REMOTE_PROVIDER="Test",
                    ROLO_EXPECTED_MODEL="served-version",
                )
                opts = ["--baseline"] if baseline else ["--max-tokens-field", "max_completion_tokens"]
                with patch.dict(os.environ, env):
                    main([str(batch), str(batch / "prompts/queue.jsonl"), "--run", name, *opts])
                case = batch / "runs" / name / "job-1"
                row = audit(case, batch / "checked" / name / case.name, guides(batch))
                self.assertTrue(row["outcome_pass"], row)
                self.assertEqual(row["eligible"], not baseline, row)
                self.assertEqual(row["replay_pass"], not baseline)
                self.assertIsNone(row["first_cached_tokens"])
                self.assertIsNone(row["completion_tokens"])
                self.assertEqual(row["teacher"]["reported_model"], "served-version")
                self.assertEqual(row["teacher"]["id"], "alias")
                self.assertEqual(len(requests), 2 if baseline else 3)
                self.assertEqual(requests[0]["tools"][0]["function"]["name"] == "openpyxl", baseline)
                for req in requests:
                    self.assertNotIn("top_k", req)
                    self.assertNotIn("top_p", req)
                    self.assertEqual(req["max_tokens" if baseline else "max_completion_tokens"], 4096)
                    self.assertNotIn("max_completion_tokens" if baseline else "max_tokens", req)
                self.assertNotIn("endpoint", read(case.parent / "plan.json"))
                for file in batch.rglob("*"):
                    if file.is_file():
                        self.assertNotIn(KEY.encode(), file.read_bytes(), file.name)
                        self.assertNotIn(url.encode(), file.read_bytes(), file.name)

    def test_transient_transport_retries_and_fatal_rejection(self):
        from urllib.error import HTTPError

        calls = []
        ok_sse = sse("served-version", 1, "done", {"prompt_tokens": 5, "completion_tokens": 2}, "stop")

        class FakeResp:
            def __enter__(self):
                return iter([ok_sse])

            def __exit__(self, *_):
                pass

        def flaky_open(req, timeout=None):
            calls.append(1)
            if len(calls) == 1:
                raise HTTPError(req.full_url, 503, "unavailable", {}, BytesIO(b"upstream overload"))
            if len(calls) == 2:
                raise HTTPError(req.full_url, 429, "rate", {}, BytesIO(b'{"error":"rate_limit_exceeded"}'))
            return FakeResp()

        api = RemoteModel("alias", "https://example.com/v1", KEY, expected_model="served-version", max_retries=2, backoff_base=0)
        api.opener.open = flaky_open
        raw = api(canonical(dict(model="alias", stream=True)), 1)
        self.assertEqual(raw, ok_sse)
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(api.generation["transport_retries"]), 2)

        quota_calls = []

        def quota_open(req, timeout=None):
            quota_calls.append(1)
            raise HTTPError(req.full_url, 429, "quota", {}, BytesIO(b'{"error":"insufficient_quota"}'))

        api.opener.open = quota_open
        with self.assertRaisesRegex(RuntimeError, "HTTP 429 insufficient_quota"):
            api(canonical(dict(model="alias", stream=True)), 1)
        self.assertEqual(len(quota_calls), 1)

        # Mid-stream truncated SSE (HTTP 200 without [DONE] or without response.completed) retries cleanly.
        trunc_calls = []

        class PartialResp:
            def __init__(self, chunk):
                self.chunk = chunk

            def __enter__(self):
                return iter([self.chunk])

            def __exit__(self, *_):
                pass

        def truncated_then_ok(req, timeout=None):
            trunc_calls.append(1)
            if len(trunc_calls) == 1:
                return PartialResp(b'data: {"id":"1","model":"served-version","choices":[]}\n\n')
            if len(trunc_calls) == 2:
                return PartialResp(b'data: {"id":"1","broken_json\n\ndata: [DONE]\n\n')
            return FakeResp()

        api.opener.open = truncated_then_ok
        raw = api(canonical(dict(model="alias", stream=True)), 1)
        self.assertEqual(raw, ok_sse)
        self.assertEqual(len(trunc_calls), 3)
        self.assertTrue(
            all(r["reason"].startswith("truncated stream:") for r in api.generation["transport_retries"])
        )

    def test_self_repaired_audit_workers_retry_and_track_filter(self):
        import threading

        lock = threading.Lock()
        attempts_by_prompt = {}

        def handler(path, body):
            self.assertEqual(path, "/v1/responses")
            req = json.loads(body)
            user_text = next(i["content"] for i in req["input"] if i.get("role") == "user")
            tools = [t["name"] for t in req["tools"]]
            output = []
            if "skip_skill" in tools:
                with lock:
                    attempts_by_prompt[user_text] = attempts_by_prompt.get(user_text, 0) + 1
                    try_no = attempts_by_prompt[user_text]
                if "JOB2" in user_text and try_no == 1:
                    return b"data: {}\n\n"
                if "JOB3" in user_text:
                    return b"data: {}\n\n"
                output.append(dict(type="function_call", name="xlsx", arguments="{}", call_id="sel"))
            else:
                fn_calls = [i for i in req["input"] if i.get("type") == "function_call"]
                if "JOB1" in user_text and len(fn_calls) == 1:
                    # First openpyxl call intentionally uses a missing sheet name (exit_code != 0), then self-repairs.
                    bad = dict(
                        path="input.xlsx",
                        output="fixed.xlsx",
                        edits=[dict(sheet="NoSuchSheet", cell="B7", value=FORMULA)],
                    )
                    output.append(
                        dict(type="function_call", name="openpyxl", arguments=json.dumps(bad), call_id="bad_edit")
                    )
                elif ("JOB1" in user_text and len(fn_calls) == 2) or ("JOB1" not in user_text and len(fn_calls) == 1):
                    good = dict(
                        path="input.xlsx",
                        output="fixed.xlsx",
                        edits=[dict(sheet="Expenses", cell="B7", value=FORMULA)],
                    )
                    output.append(
                        dict(type="function_call", name="openpyxl", arguments=json.dumps(good), call_id="good_edit")
                    )
                else:
                    output.append(
                        dict(
                            type="message",
                            role="assistant",
                            phase="final_answer",
                            content=[dict(type="output_text", text="fixed.xlsx")],
                        )
                    )
            res = dict(
                status="completed",
                model="served-version",
                output=output,
                usage=dict(input_tokens=10, output_tokens=8, total_tokens=18),
            )
            return b"data: " + canonical(dict(type="response.completed", response=res)) + b"\n\n"

        with TemporaryDirectory() as tmp, endpoint(handler, KEY) as port:
            batch = Path(tmp)
            t1 = dict(fixture(batch), prompt="JOB1: Deduct refunds from charges in B7. Save fixed.xlsx.")
            t2 = dict(
                t1,
                task_id="job-2",
                template_id="expense-net-2",
                seed=26,
                prompt="JOB2: Deduct refunds from charges in B7. Save fixed.xlsx.",
            )
            t3 = dict(
                t1,
                task_id="job-3",
                template_id="expense-net-3",
                seed=27,
                prompt="JOB3: Deduct refunds from charges in B7. Save fixed.xlsx.",
            )
            t4 = dict(
                t1,
                task_id="job-4",
                template_id="expense-net-4",
                seed=28,
                prompt="JOB4: Deduct refunds from charges in B7. Save fixed.xlsx.",
            )
            # Re-freeze with 4 tasks where job-3 will fail in the middle while job-4 completes concurrently.
            for t in (t1, t2, t3, t4):
                t["template_id"] = "expense-net"
            (batch / "prompts/queue.jsonl").write_bytes(b"".join(canonical(t) + b"\n" for t in (t1, t2, t3, t4)))
            (batch / "frozen.json").unlink()
            write(
                batch / "frozen.json",
                dict(
                    questions={t["task_id"]: digest(canonical(t)) for t in (t1, t2, t3, t4)},
                    source_lock=digest((batch / "sources.lock.json").read_bytes()),
                ),
            )
            env = dict(
                ROLO_REMOTE_API_KEY=KEY,
                ROLO_REMOTE_URL=f"http://127.0.0.1:{port}/v1/responses",
                ROLO_REMOTE_PROTOCOL="responses",
                ROLO_REMOTE_PROVIDER="Test",
                ROLO_REMOTE_MODEL="alias",
                ROLO_EXPECTED_MODEL="served-version",
            )
            with patch.dict(os.environ, env):
                main(
                    [
                        str(batch),
                        str(batch / "prompts/queue.jsonl"),
                        "--run",
                        "par",
                        "--workers",
                        "2",
                        "--retry-failed",
                        "1",
                        "--continue-on-error",
                        "--transport-retries",
                        "0",
                    ]
                )
            run_dir = batch / "runs/par"
            self.assertEqual(read(run_dir / "plan.json")["ids"], ["job-1", "job-2", "job-3", "job-4"])
            self.assertTrue((run_dir / "_interrupted/job-2-try1/interrupted.json").is_file())
            self.assertTrue((run_dir / "job-2/result.json").is_file())
            self.assertTrue((run_dir / "job-3/interrupted.json").is_file())
            self.assertTrue((run_dir / "_interrupted/job-3-try1/interrupted.json").is_file())
            self.assertTrue((run_dir / "job-4/result.json").is_file())

            catalog = guides(batch)
            r1 = audit(run_dir / "job-1", batch / "checked/par/job-1", catalog)
            r2 = audit(run_dir / "job-2", batch / "checked/par/job-2", catalog)
            r4 = audit(run_dir / "job-4", batch / "checked/par/job-4", catalog)
            self.assertTrue(r1["eligible"] and r1["self_repaired"] and r1["tool_error_count"] == 1)
            self.assertTrue(r2["eligible"] and not r2["self_repaired"] and r2["tool_error_count"] == 0)
            self.assertTrue(r4["eligible"] and not r4["self_repaired"])
            sup1 = read(batch / "checked/par/job-1/supervision.json")
            self.assertEqual(sup1["excluded_calls"], [dict(call_id="bad_edit", reason="error")])
            self.assertEqual(sup1["target_call_ids"], ["good_edit"])

            # Distinct templates for reviewed() uniqueness check, re-sign review for job-1 and job-2
            record(batch, "par", "job-1", True, "self-repaired approved", "tester")
            self.assertEqual(len(reviewed(batch, partial=True, track="all")[0]["xlsx"]), 1)
            self.assertEqual(len(reviewed(batch, partial=True, track="self_repaired")[0]["xlsx"]), 1)
            self.assertEqual(len(reviewed(batch, partial=True, track="clean")[0]["xlsx"]), 0)

            # Fatal model identity mismatch must immediately abort even with --retry-failed and --continue-on-error.
            bad_env = dict(env, ROLO_EXPECTED_MODEL="different-served-model")
            with patch.dict(os.environ, bad_env), self.assertRaisesRegex(ValueError, "response model"):
                main(
                    [
                        str(batch),
                        str(batch / "prompts/queue.jsonl"),
                        "--run",
                        "fatalrun",
                        "--retry-failed",
                        "2",
                        "--continue-on-error",
                    ]
                )
            self.assertFalse((batch / "runs/fatalrun/_interrupted").exists())

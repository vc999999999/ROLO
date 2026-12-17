"""Regression controls. These test cases never enter a production batch."""

import os
from base64 import b64decode
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from openpyxl import load_workbook

from rolo.production import evaluate
from rolo.production.release import identity
from rolo.production.replay_public import RUNNER, sheet_hash
from rolo.production.review import fingerprint, record
from rolo.production.selftest import add_selftest, example
from rolo.production.session import Workspace, decode_files, files_at
from rolo.production.workbook import BOOK_SCRIPT
from rolo.storage import Evidence, write


class ReleaseGuards(unittest.TestCase):
    def test_workbook_identity_ignores_only_volatile_metadata(self):
        def book(timestamp, formula):
            data = BytesIO()
            with ZipFile(data, "w") as z:
                z.writestr("docProps/core.xml", f"<dcterms:modified>{timestamp}</dcterms:modified>")
                z.writestr("xl/worksheets/sheet1.xml", formula)
            return sheet_hash(data.getvalue())

        self.assertEqual(book("a", "A1+B1"), book("b", "A1+B1"))
        self.assertNotEqual(book("a", "A1+B1"), book("a", "A1*B1"))

    def test_review_is_bound_to_artifacts(self):
        with TemporaryDirectory() as tmp:
            batch = Path(tmp)
            folder = batch / "checked" / "first" / "job-1"
            write(
                folder / "audit.json",
                dict(
                    eligible=True,
                    outcome_pass=True,
                    replay_pass=True,
                    route_pass=True,
                    delivered=True,
                    baseline=False,
                    task_id="job-1",
                    source_run="first",
                ),
            )
            write(folder / "sample.json", {})
            write(folder / "supervision.json", {})
            record(batch, "first", "job-1", True, "Reviewed the trace", "test")
            before = fingerprint(folder)
            (folder / "supervision.json").write_text('{"changed":true}')
            self.assertNotEqual(before, fingerprint(folder))
            with self.assertRaises(FileExistsError):
                record(batch, "first", "job-1", True, "Duplicate", "test")

    def test_public_key_cannot_replace_signing_key(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "signing.key"
            key, kid, pem = identity(p)
            self.assertEqual(p.stat().st_mode & 0o777, 0o600)
            self.assertEqual(identity(p)[1:], (kid, pem))
            self.assertNotIn("PRIVATE", pem)
            key.public_key().verify(key.sign(b"manifest"), b"manifest")
            p.write_text(pem)
            with self.assertRaises(ValueError):
                identity(p)


class PublicExercises(unittest.TestCase):
    def test_live_workbook_tool_and_public_replay(self):
        _, case = example("xlsx")
        args = [
            dict(path="input.xlsx"),
            dict(
                path="input.xlsx", output="fixed.xlsx", edits=[dict(sheet="Route", cell="B4", value="=B2+B3")]
            ),
        ]
        inputs = decode_files(case["inputs"])
        calls = []
        feedback = {}
        with TemporaryDirectory() as tmp:
            store = Evidence(tmp)
            with Workspace("rolo-p0:1", inputs, store) as box:
                for i, arg in enumerate(args):
                    key = "call" + str(i)
                    entry, text = box.call(key, "openpyxl", arg)
                    self.assertEqual(entry["exit_code"], 0, text)
                    calls.append(dict(id=key, function=dict(name="openpyxl", arguments=arg)))
                    feedback[key] = text
                files = files_at(store, entry["after"])
            self.assertEqual(inputs["input.xlsx"], files["input.xlsx"])
            self.assertIn("B4", feedback["call0"])
            self.assertIn("=B2+B3", feedback["call1"])
            self.assertEqual(load_workbook(BytesIO(files["fixed.xlsx"])).active["B4"].value, "=B2+B3")
            result = evaluate.isolated(
                "rolo-p0:1",
                RUNNER,
                dict(inputs=case["inputs"], calls=calls, tools=dict(openpyxl=BOOK_SCRIPT)),
            )
            self.assertEqual(result["feedback"], feedback)
            self.assertEqual(sheet_hash(b64decode(result["workbook"])), sheet_hash(files["fixed.xlsx"]))

    def exercise(self, name, submission, bad):
        web = name in ("webapp-testing", "frontend-design")
        image = "rolo-batch:1" if web else "rolo-p0:1"
        with TemporaryDirectory() as tmp:
            pkg = Path(tmp)
            add_selftest(pkg, name)
            script = pkg / "scripts/evaluate.py"
            script.parent.mkdir()
            script.write_bytes(Path(evaluate.__file__).read_bytes())
            reply = pkg / "reply"
            cmd = [sys.executable, "-B", str(script)]
            subprocess.run([*cmd, "--extract", str(reply)], capture_output=True, check=True)
            submission(reply)

            def verify():
                return subprocess.run(
                    [*cmd, "--image", image, "--submission", str(reply)],
                    text=True,
                    capture_output=True,
                    timeout=100,
                )

            good = verify()
            self.assertEqual(good.returncode, 0, good.stdout + good.stderr)
            bad(reply)
            result = verify()
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("false", result.stdout)

    def test_debugger(self):
        def solve(d):
            (d / "app.py").write_text("def final_price(price,credit): return max(0,price-credit)\n")
            (d / "test_app.py").write_text("import app\nassert app.final_price(4,2)==2\n")

        self.exercise("diagnosing-bugs", solve, lambda d: (d / "test_app.py").write_text("pass\n"))

    def test_test_first(self):
        def solve(d):
            (d / "app.py").write_text("def doubles(values): return [x*2 for x in values]\n")
            (d / "test_app.py").write_text("import app\nassert app.doubles([1])==[2]\n")

        self.exercise("tdd", solve, lambda d: (d / "app.py").write_text("def doubles(values):return [2]\n"))

    def test_formulas(self):
        def save(d, formula):
            book = load_workbook(d / "input.xlsx")
            book.active["B4"] = formula
            book.save(d / "fixed.xlsx")

        self.exercise("xlsx", lambda d: save(d, "=B2+B3"), lambda d: save(d, "=80"))

    @unittest.skipUnless(os.environ.get("ROLO_BROWSER_TESTS"), "requires the production browser image")
    def test_responsive_page(self):
        def page(d, hall):
            (d / "index.html").write_text(f"""<!doctype html><style>body{{margin:1em}}</style>
            <h1>Open Studio</h1><p>{hall} Sunday 12:30</p>
            <button onclick="document.querySelector('aside').hidden=false">Access</button>
            <aside hidden>North entrance</aside>""")

        self.exercise("frontend-design", lambda d: page(d, "Hall 8"), lambda d: page(d, "Hall 3"))

    @unittest.skipUnless(os.environ.get("ROLO_BROWSER_TESTS"), "requires the production browser image")
    def test_browser_proof(self):
        def solve(d):
            store = Evidence(d.parent / "sandbox")
            with Workspace("rolo-batch:1", {"index.html": (d / "index.html").read_bytes()}, store) as box:
                entry, text = box.call(
                    "exercise",
                    "browser",
                    {
                        "actions": [{"action": "click", "selector": "button"}],
                        "screenshot": "proof.png",
                        "text_selector": "output",
                        "text_file": "result.txt",
                    },
                )
                self.assertEqual(entry["exit_code"], 0, text)
                for name, blob in files_at(store, entry["after"]).items():
                    (d / name).write_bytes(blob)

        self.exercise("webapp-testing", solve, lambda d: (d / "result.txt").write_text("Upcoming"))

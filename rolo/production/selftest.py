"""Public exercises are disjoint from the production and validation tasks."""

from io import BytesIO
from ..storage import write
from .session import encode_files
from .judge import BOOK, BROWSER, HERE, PYTHON


def example(name):
    if name in ("diagnosing-bugs", "tdd"):
        if name == "diagnosing-bugs":
            code = b"def final_price(price, credit):\n    return price + credit\n"
            prompt = (
                "Fix final_price in app.py. Subtract the credit without letting price drop below zero. "
                "Include test_app.py, a runnable regression test that fails against the input."
            )
            fn, args, expected = "final_price", [[14, 2], [8, 11], [5, 0]], [12, 0, 5]
        else:
            code = b"def doubles(values):\n    raise NotImplementedError\n"
            prompt = (
                "The agreed interface is app.doubles(values). Write and run test_app.py first, then "
                "implement app.py to return a new list of numbers multiplied by two. Run the tests again."
            )
            fn, args, expected = "doubles", [[[3, -2]], [[]], [[0, 8, 4]]], [[6, -4], [], [0, 16, 8]]
        spec = dict(
            inputs=encode_files({"app.py": code}),
            deliverables=["app.py", "test_app.py"],
            name=fn,
            args=args,
            expected=expected,
        )
        return prompt, spec
    if name == "xlsx":
        from openpyxl import Workbook

        wb = Workbook()
        ws = wb.active
        ws.title = "Route"
        ws.append(["Day", "Kilometers"])
        ws.append(["Outbound", 46])
        ws.append(["Return", 34])
        ws.append(["Round trip", 0])
        blob = BytesIO()
        wb.save(blob)
        spec = dict(
            inputs=encode_files({"input.xlsx": blob.getvalue()}),
            deliverables=["fixed.xlsx"],
            check=dict(
                cells={"Route!B4": 80},
                changes=[[{"Route!B3": 12}, {"Route!B4": 58}], [{"Route!B2": 50}, {"Route!B4": 84}]],
            ),
        )
        return "Replace only Route!B4 with a live total of the two legs in input.xlsx. Save fixed.xlsx.", spec
    if name == "frontend-design":
        spec = dict(
            inputs={},
            deliverables=["index.html"],
            check=dict(
                type="design",
                labels=["Open Studio", "Hall 8", "Sunday 12:30"],
                button="Access",
                change="North entrance",
            ),
        )
        return (
            "Design a single-file, responsive offline index.html. Show Open Studio, Hall 8 and Sunday 12:30. "
            "A button named Access must reveal North entrance on its first click."
        ), spec
    if name == "webapp-testing":
        page = b"""<!doctype html><title>Walks</title><button onclick="document.querySelector('output').textContent='Meet at 08:15'">Schedule</button><output>Upcoming</output>"""
        spec = dict(
            inputs=encode_files({"index.html": page}),
            deliverables=["proof.png", "result.txt"],
            check=dict(type="browser", actions=[["click", "button"]], answer="Meet at 08:15"),
        )
        return (
            "Open index.html in Chromium. Click Schedule and save proof.png and the exact resulting "
            "output text in result.txt. Keep the page unchanged."
        ), spec
    raise ValueError(name)


def program(name):
    # The distributed grader receives data over stdin. Run all user code in Docker.
    prelude = 'import json,sys,io,base64\nr=json.load(sys.stdin)\ns=r["case"]\nf=r["outputs"]\n'
    if name in ("diagnosing-bugs", "tdd"):
        body = PYTHON
        prelude += """p=dict(name=s['name'],args=s['args'],files=dict(old=s['inputs']['app.py'],new=f['app.py'],test=f['test_app.py']))
"""
        ending = """print(json.dumps(dict(examples=out['exit']==0 and json.loads(out['output'])==s['expected'],
    old_failed=out['red']!=0, new_passed=out['green']==0)))"""
    elif name == "xlsx":
        body = (HERE.parent / "grade.py").read_text().split("if __name__ ==")[0] + BOOK
        prelude += """p=dict(files=dict(old=s['inputs']['input.xlsx'],new=f['fixed.xlsx']),check=s['check'])
"""
        ending = "print(json.dumps(out))"
    else:
        body = BROWSER
        prelude += """p=dict(files={'page':f.get('index.html') or s['inputs']['index.html'],'shot':f.get('proof.png','')},check=s['check'])
"""
        ending = """checks=out['checks']
if 'result.txt' in f:
    checks['observed']=base64.b64decode(f['result.txt']).decode().strip()==s['check']['answer']
print(json.dumps(checks))"""
    return (
        prelude
        + "sys.stdin=io.StringIO(json.dumps(p))\nreal_output=sys.stdout\nsys.stdout=io.StringIO()\n"
        + body
        + "\nout=json.loads(sys.stdout.getvalue())\nsys.stdout=real_output\n"
        + ending
        + "\n"
    )


def add_selftest(path, name):
    prompt, spec = example(name)
    root = path / "evaluation"
    write(root / "inputs/exercise.json", spec)
    write(
        root / "tasks.jsonl",
        dict(
            task_id="public-check-01",
            template_id="self-test-" + name,
            input="inputs/exercise.json",
            grader="graders/check.py",
            prompt=prompt,
        ),
    )
    (root / "graders").mkdir()
    (root / "graders/check.py").write_text(program(name))

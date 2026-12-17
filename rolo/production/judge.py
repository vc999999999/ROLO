"""Outcome checks for batch 001. No generated program or page runs on the host."""

import json
from pathlib import Path
import re

from ..grade import read_submission
from ..sandbox import docker
from ..storage import canonical
from .session import BATCH_POLICY, decode_files, encode_files

HERE = Path(__file__).parent
PYTHON = """
import json, subprocess, sys, base64
from pathlib import Path
p = json.load(sys.stdin)
def restore(name, key):
    Path(name).write_bytes(base64.b64decode(p['files'][key]))
def execute(command, data=None):
    r = subprocess.run(['python3', '-B', *command], input=data, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, timeout=6)
    return r.returncode, r.stdout[-10000:].decode(errors='replace'), r.stderr[-1024:].decode(errors='replace')
restore('app.py','old')
restore('test_app.py','test')
red = execute(['test_app.py'])
restore('app.py','new')
restore('test_app.py','test')
green = execute(['test_app.py'])
restore('app.py','new')
script = '''import json,app,sys
f=getattr(app,sys.argv[1])
print(json.dumps([f(*args) for args in json.load(sys.stdin)],allow_nan=False))'''
status, data, error = execute(['-c',script,p['name']],json.dumps(p['args']).encode())
print(json.dumps(dict(red=red[0], failure=red[2], green=green[0], exit=status, output=data)))
"""
BOOK = """
p=json.load(sys.stdin)
a,b=(read_submission(base64.b64decode(p['files'][x])) for x in ('old','new'))
cells=p['check']['cells']
def cell(book, ref):
    tab, addr=ref.split('!')
    return book[tab][addr]
def rest(book):
    sheet=book.active
    return [book.sheetnames, str(sheet.merged_cells),
            [i for i,r in sheet.row_dimensions.items() if r.hidden],
            [(c.coordinate,c.value) for row in sheet for c in row
             if c.value is not None and sheet.title+'!'+c.coordinate not in cells]]
results={'only_requested_cells':rest(a)==rest(b),
         'formula_cells':all(cell(b,k).data_type=='f' for k in cells)}
source=Path('inputs').resolve()
dest=Path('outputs').resolve()
source.mkdir()
dest.mkdir()
variants=[[{},cells], *p['check']['changes']]
for i,(delta,expected) in enumerate(variants):
    original=read_submission(base64.b64decode(p['files']['new']))
    for addr,x in delta.items():
        cell(original,addr).value=x
    original.save(source/f'{i}.xlsx')
calculate(source,dest)
import math
for i,(_,expected) in enumerate(variants):
    wb=load_workbook(dest/f'{i}.xlsx',data_only=True)
    for addr,x in expected.items():
        got=cell(wb,addr).value
        results[f'calc-{i}-{addr}']=type(got) in (float,int) and math.isclose(got,x,abs_tol=1e-6)
print(json.dumps(results))
"""
BROWSER = """
import base64, hashlib, json, re, sys, struct
from pathlib import Path
from playwright.sync_api import sync_playwright
p=json.load(sys.stdin)
c=p['check']
def data(name):
    return base64.b64decode(p['files'][name])
Path('index.html').write_bytes(data('page'))
def norm(text):
    return ''.join(text.casefold().split())
checks={}
shots={}
with sync_playwright() as api:
    browser=api.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
    if c['type']=='browser':
        png=data('shot')
        assert png[:8]==b'\\x89PNG\\r\\n\\x1a\\n'
        w,h=struct.unpack('>II',png[16:24])
        assert 280<=w<=2500 and 180<=h<=2500
        sizes=[(w,h)]
    else:
        sizes=[(375,812),(1440,900)]
    for w,h in sizes:
        page=browser.new_page(viewport={'width':w,'height':h})
        page.set_default_timeout(3500)
        remote=[]
        def route(r):
            if r.request.url.startswith(('http:','https:')):
                remote.append(1)
                r.abort()
            else:
                r.continue_()
        page.route('**/*',route)
        page.goto(Path('index.html').resolve().as_uri())
        if c['type']=='browser':
            for op,selector,*args in c['actions']:
                getattr(page.locator(selector),op)(*args)
            page.get_by_text(c['answer'], exact=True).first.wait_for(state='visible')
            checks['screenshot_after_interaction']=page.screenshot()==png
        else:
            body=page.locator('body')
            text=norm(body.inner_text())
            checks[f'{w}-mandatory']=all(norm(s) in text for s in c['labels'])
            checks[f'{w}-no_overflow']=page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
            checks[f'{w}-styled']=page.evaluate('document.querySelectorAll("style,[style]").length>0')
            page.evaluate('document.fonts.ready')
            shots[str(w)]=base64.b64encode(page.screenshot()).decode()
            if c.get('button'):
                checks[f'{w}-initial_state']=norm(c['change']) not in text
                button=page.get_by_role('button',name=c['button'],exact=True).first
                button.click()
                checks[f'{w}-click']=norm(c['change']) in norm(body.inner_text())
            else:
                checks[f'{w}-title']=page.locator('h1').count()==1 and page.locator('h1').is_visible()
                checks[f'{w}-hierarchy']=page.locator('h1').first.evaluate(
                    'el=>parseFloat(getComputedStyle(el).fontSize)>=24') if page.locator('h1').count() else False
            checks[f'{w}-offline']=not remote
        page.close()
    browser.close()
print(json.dumps(dict(checks=checks,shots=shots)))
"""


def probe(image, program, files, **data):
    raw = docker(
        "run",
        "--rm",
        "-i",
        *BATCH_POLICY,
        image,
        "timeout",
        "65",
        "python3",
        "-I",
        "-B",
        "-c",
        program,
        stdin=canonical(dict(files=encode_files(files), **data)),
        timeout=75,
    )
    return json.loads(raw)


def check_python(image, task, files, timeline, old):
    spec = task["check"]
    program, tests = files.get("app.py"), files.get("test_app.py")
    if not program or not tests or program == old:
        return {"implementation_and_tests": False}
    examples = spec["examples"]
    args = [x if isinstance(x, list) and "," in old.decode().split(")")[0] else [x] for x, _ in examples]
    r = probe(image, PYTHON, {"old": old, "new": program, "test": tests}, name=spec["function"], args=args)
    try:
        actual = json.loads(r["output"])
    except ValueError:
        actual = None
    expected = [y for _, y in examples]
    result = dict(
        independent_cases=r["exit"] == 0 and canonical(actual) == canonical(expected),
        original_fails=r["red"] != 0
        and any(e in r["failure"] for e in ("AssertionError", "NotImplementedError")),
        final_passes=r["green"] == 0,
    )
    if "test_app.py" in task["inputs"]:
        result["original_tests_unchanged"] = tests == decode_files(task["inputs"])["test_app.py"]
    red, green, repro = False, False, False
    changed = False
    for step in timeline:
        if step["name"] != "bash":
            continue
        if step["app_before"] != old or step["app_after"] != old:
            changed = True
        if not changed and step["exit"] != 0 and step["test_after"] and "test_app.py" in step["command"]:
            if any(e in step["feedback"] for e in ("AssertionError", "NotImplementedError")):
                red = True
        if not changed and ("from app import" in step["command"] or "import app" in step["command"]):
            repro |= bool(step["feedback"].split("[exit")[0].strip())
        if (
            step["app_before"] == program
            and step["app_after"] == program
            and "test_app.py" in step["command"]
        ):
            green |= step["exit"] == 0 and step["test_after"] == tests
    result["test_executed_after_change"] = green
    result["failure_before_change" if task["category"] == "tdd" else "reproduction_before_change"] = (
        red if task["category"] == "tdd" else red or repro
    )
    return result


def effective_check(task):
    """Also vary transaction types, using only the frozen input, never the submission."""
    spec = task["check"]
    if task.get("template_id") != "expense-net":
        return spec
    ws = read_submission(decode_files(task["inputs"])["input.xlsx"])["Expenses"]
    signs = {"Charge": 1, "Refund": -1, "Void": 0}
    rows = [(ws[f"A{i}"].value, ws[f"B{i}"].value) for i in range(2, 7)]
    net = sum(signs[kind] * amount for kind, amount in rows)
    if spec["cells"] != {"Expenses!B7": net}:
        raise ValueError("invalid expense reference")
    changes = list(spec["changes"])
    for n, (kind, amount) in enumerate(rows, 2):
        new = {"Charge": "Refund", "Refund": "Void", "Void": "Charge"}[kind]
        expected = net + (signs[new] - signs[kind]) * amount
        changes.append([{f"Expenses!A{n}": new}, {"Expenses!B7": expected}])
    return dict(spec, changes=changes)


def grade(image, task, files, timeline, reply):
    spec = effective_check(task)
    kind = spec["type"]
    inputs = decode_files(task["inputs"])
    shots = {}
    if kind == "exact":
        checks = {"exact_reply": reply.strip() == spec["answer"], "unchanged": files == inputs}
    elif kind == "python":
        checks = check_python(image, task, files, timeline, inputs["app.py"])
    elif kind == "workbook":
        checks = {
            "input_preserved": files.get("input.xlsx") == inputs["input.xlsx"],
            "saved": bool(files.get("fixed.xlsx")),
        }
        if all(checks.values()):
            source = (HERE.parent / "grade.py").read_text().split("if __name__ ==")[0]
            checks.update(
                probe(
                    image,
                    source + BOOK,
                    {"old": inputs["input.xlsx"], "new": files["fixed.xlsx"]},
                    check=spec,
                )
            )
    elif kind in ("design", "browser"):
        page = files.get("index.html")
        checks = {"page_present": bool(page)}
        if kind == "browser":
            checks.update(
                unchanged=page == inputs["index.html"],
                screenshot=bool(files.get("proof.png")),
                observed=files.get("result.txt", b"").decode(errors="replace").strip() == spec["answer"],
            )
        elif page:
            checks["no_remote_assets"] = not bool(
                re.search(rb"""(?:src\s*=|href\s*=|url\(|@import)\s*["']?https?://""", page, re.I)
            )
        if all(checks.values()):
            result = probe(image, BROWSER, {"page": page, "shot": files.get("proof.png", b"")}, check=spec)
            shots = decode_files(result["shots"])
            checks.update(result["checks"])
    else:
        raise ValueError("unknown task type")
    return checks, shots

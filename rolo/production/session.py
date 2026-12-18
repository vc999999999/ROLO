"""Each attempt starts in a new offline container. Only selected guides enter its workspace."""

import base64
import json
from pathlib import Path, PurePosixPath
import random
import time

import yaml

from ..capture import Capture
from ..checks import require
from ..sandbox import Box, POLICY, TOOLS, docker
from ..storage import Evidence, canonical, digest, read, write, ms
from .browser import BROWSER_HELP, BROWSER_SCRIPT, BROWSER_TOOL
from .workbook import BOOK_HELP, BOOK_SCRIPT, BOOK_TOOL

# Chromium needs more than 96 threads even for a single offline tab.
BATCH_POLICY = ["--pids-limit=320" if flag.startswith("--pids-limit=") else flag for flag in POLICY]
LIMITS = dict(
    max_tokens=4096,
    max_turns=12,
    max_consecutive_failures=3,
    timeout_ms=840000,
    context_window=12288,
    truncation_mode="head_tail",
)
BASE = (
    "You are an offline agent working in a fresh directory. Use the tools to complete the user's request. "
    "All input files are in the current directory. Use relative paths. Python 3, openpyxl and LibreOffice "
    "are installed. Use one tool per turn. Each bash call starts a fresh shell. Use real newlines in "
    "scripts. For workbook editing call python with an openpyxl script. For programming tasks, use write "
    "and run tests with bash. Check your work. Do not repeat unchanged calls. "
    "Keep the final reply short, in the user's language. There is no package installation. "
    "All required libraries are available. Do not search for packages or for files you need to create."
)
SCRIPT_ARGS = dict(
    type="object",
    properties={
        "script": {
            "type": "string",
            "description": "Inline Python source code with real newlines. Never a file name or a shell command.",
        }
    },
    required=["script"],
    additionalProperties=False,
)
PY = dict(
    name="python",
    description="Run a Python 3 script in the working directory. openpyxl is installed.",
    parameters=SCRIPT_ARGS,
)
OPEN_PAGE = """
from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
    try:
        page = browser.new_page()
        page.set_default_timeout(3200)
        page.goto(Path('index.html').resolve().as_uri())
        exec(compile(SCRIPT, '<playwright>', 'exec'))
    finally:
        browser.close()
"""
DECISION = (
    "You are an offline agent. First, call exactly one of the available guide tools with {}. "
    "Match the primary goal to a guide description. Distinguish existing failures from new requirements. "
    "A mention of a file type or a test command alone is not a reason to choose a guide. "
    "If none is relevant, call skip_skill with {}. "
    "The first call only selects guidance. Then use the new tools to complete the user's task."
)
EMPTY_ARGS = dict(type="object", properties={}, additionalProperties=False)
INSTALL = """
import base64, json, pathlib, sys
for name, encoded in json.load(sys.stdin).items():
    path = pathlib.Path(name)
    assert not path.is_absolute() and '..' not in path.parts
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(base64.b64decode(encoded))
"""


def guides(root: Path):
    result = {}
    for s in read(root / "sources.lock.json"):
        prefix = "skills/" + s["name"] + "/"
        files = {}
        for f in s["files"]:
            path = root / f["path"]
            require(
                path.resolve().is_relative_to(root.resolve()) and not path.is_symlink(), "unsafe source"
            )
            data = path.read_bytes()
            require(digest(data) == f["sha256"], "source changed " + f["path"])
            if f["path"].startswith(prefix):
                files[f["path"][len(prefix) :]] = data
        front = yaml.safe_load(files["SKILL.md"].decode().split("---", 2)[1])
        require(front["name"] == s["name"] and not front.get("disable-model-invocation"), "not selectable")
        require(
            s["name"] not in result
            and s["name"] not in {t["name"] for t in [*TOOLS, BROWSER_TOOL, BOOK_TOOL, PY]}
            and s["name"] != "skip_skill"
            and front["description"],
            "invalid catalog",
        )
        result[s["name"]] = (front["description"], files)
    require(len(result) >= 5, "need at least five candidates")
    return result


def encode_files(files):
    return {n: base64.b64encode(b).decode() for n, b in files.items()}


def decode_files(files):
    return {n: base64.b64decode(b, validate=True) for n, b in files.items()}


class Workspace(Box):
    def __init__(
        self,
        image,
        inputs,
        store,
        catalog=None,
        reminder="",
        *,
        strict_snapshots=False,
        truncation_mode="tail",
    ):
        super().__init__(
            image, inputs, store, strict_snapshots=strict_snapshots, truncation_mode=truncation_mode
        )
        self.catalog = catalog or {}
        self.reminder = reminder
        self.selected = None

    def install(self, files):
        for name, data in files.items():
            require(
                not PurePosixPath(name).is_absolute() and ".." not in PurePosixPath(name).parts,
                "unsafe input",
            )
            self._remember_blob(data)
        self._last_snap = None
        docker(
            "exec",
            "-i",
            self.name,
            "python3",
            "-I",
            "-B",
            "-c",
            INSTALL,
            stdin=canonical(encode_files(files)),
        )

    def __enter__(self):
        docker("run", "--rm", "-d", "--name", self.name, *BATCH_POLICY, self.image, "sleep", "1000")
        try:
            self.install(self.frozen)
            self.initial = self.snapshot()
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_):
        docker("rm", "-f", self.name)

    def snapshot(self):
        snap = self.store.put(self.snapshot_files())
        self._last_snap = snap
        return snap

    def call(self, call_id, name, args):
        if name in ("python", "playwright", "browser", "openpyxl"):
            implementations = {"browser": BROWSER_SCRIPT, "openpyxl": BOOK_SCRIPT}
            if name in implementations:
                script = "request=" + repr(args) + "\n" + implementations[name]
            else:
                script = args["script"]
            if name in ("playwright", "browser"):
                script = OPEN_PAGE.replace("SCRIPT", repr(script))
            cmd = "python3 - <<'ROLO_INPUT'\n" + script + "\nROLO_INPUT"
            result, text = super().call(call_id, "bash", {"command": cmd})
            result.update(name=name, args=args)
            return result, text
        if name not in self.catalog and name != "skip_skill":
            return super().call(call_id, name, args)
        before = self._before_snapshot()
        self._last_snap = None
        start = time.monotonic()
        chosen = "none" if name == "skip_skill" else name
        if not self.selected and chosen == "none":
            self.selected = chosen
            code, text = 0, "No guide selected. Proceed directly." + self.reminder
        elif self.selected or chosen not in self.catalog:
            code, text = 1, "Unknown skill or guide already loaded."
        else:
            self.selected = chosen
            files = self.catalog[chosen][1]
            self.install({"guide/" + n: b for n, b in files.items()})
            code, text = 0, "Resources are under guide/.\n" + files["SKILL.md"].decode() + self.reminder
        raw = {"stdout": self.store.put(text), "stderr": self.store.put(b"")}
        return dict(
            call_id=call_id,
            name=name,
            args=args,
            exit_code=code,
            raw_output_ref=self.store.put(raw),
            tool_result_ref=self.store.put(text),
            truncated=False,
            before=before,
            after=self.snapshot(),
            elapsed_ms=ms(start),
        ), text


def files_at(store, snapshot):
    return {
        k[5:]: store.get(v["ref"])
        for k, v in json.loads(store.get(snapshot)).items()
        if k.startswith("work/") and not k.startswith("work/guide/") and "ref" in v
    }


def run(directory, task, model, image, catalog, seed, *, baseline=False, limits=LIMITS):
    directory.mkdir(parents=True, exist_ok=False)
    store = Evidence(directory)
    names = list(catalog)
    random.Random(seed).shuffle(names)
    inputs = decode_files(task["inputs"])
    file_list = ", ".join(sorted(inputs)) if inputs else "(empty)"
    base = BASE + f"\nInitial files: {file_list}."
    if "input.xlsx" in inputs:
        base = BOOK_HELP
    if "app.py" in inputs:
        base += (
            "\nEach Python file runs in a separate process. Import any module you use. "
            "If you write a test, ensure it exercises the requested behavior, including edge cases. "
            "Use python3 in bash.\nCurrent app.py:\n" + inputs["app.py"].decode()
        )
    if "test_app.py" in inputs:
        base += "\nCurrent test_app.py:\n" + inputs["test_app.py"].decode()
    if "index.html" in inputs:
        markup = inputs["index.html"].decode().split("<main>")[-1].split("</main>")[0]
        base = "You are an offline browser operator. Use one tool per turn. Reply briefly. " + BROWSER_HELP
        base += "\nInitial HTML body:\n" + markup
    elif task.get("web"):
        base = (
            "You are an offline web designer. The workspace is empty. Write a complete index.html in "
            "one write call. Use UTF-8 and a viewport meta tag. Preserve the requested text exactly. "
            "Make the composition specific to the brief, with clear hierarchy, purposeful space and "
            "a distinctive visual detail. Check mobile layout. " + BROWSER_HELP
        )
    system = base if baseline else DECISION
    choices = [dict(name=n, description=catalog[n][0], parameters=EMPTY_ARGS) for n in names]
    choices.append(
        dict(
            name="skip_skill",
            description="No specialist guide applies. Work directly.",
            parameters=EMPTY_ARGS,
        )
    )
    ordinary = [t for t in TOOLS if not task.get("web") or t["name"] != "bash"]
    ordinary.insert(0, BROWSER_TOOL if task.get("web") else PY)
    if "index.html" in inputs:
        ordinary = [BROWSER_TOOL]
    if "input.xlsx" in inputs:
        ordinary = [BOOK_TOOL]
    tools = ordinary if baseline else [*choices, *ordinary]
    reminder = (
        "\n\nEnd of reference. Resources are relative to guide/.\n" + base + "\nTask:\n" + task["prompt"]
    )
    routing = [] if baseline else [t["name"] for t in choices]
    limits = dict(limits, routing_tools=routing)
    write(directory / "task.json", task)
    write(
        directory / "context.json",
        dict(
            image=image,
            seed=seed,
            model=model.name,
            candidates=[] if baseline else names,
            base=base,
            system=system,
            limits=limits,
            tools=tools,
            reminder=reminder,
            policy=BATCH_POLICY,
        ),
    )
    with Workspace(
        image,
        inputs,
        store,
        None if baseline else catalog,
        reminder,
        truncation_mode=limits.get("truncation_mode", "tail"),
    ) as box:
        capture = Capture(store, directory, box, model, "", system=system, tools=tools, limits=limits)
        reqs, calls = capture.run(task)
        final = box.snapshot()
    loaded = [c for c in calls if c["name"] in routing]
    choice = loaded[0]["name"] if loaded and loaded[0]["name"] != "skip_skill" else None
    delivered = False
    if choice in catalog and loaded[0]["delivered_in"]:
        delivered = store.get(loaded[0]["model_visible_output_ref"]) == store.get(
            loaded[0]["tool_result_ref"]
        )
        delivered &= catalog[choice][1]["SKILL.md"] in store.get(loaded[0]["model_visible_output_ref"])
    record = dict(
        task_id=task["task_id"],
        selected=choice,
        delivered=delivered,
        final=final,
        routed_first=bool(loaded and loaded[0] == calls[0] and len(loaded) == 1),
        requests=len(reqs),
        tools=len(calls),
        finish=reqs[-1]["finish_reason"],
        elapsed_ms=ms(capture.started),
        baseline=baseline,
    )
    write(directory / "result.json", record)
    return record

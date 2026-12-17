"""Freeze selected questions into a clean pilot with no historical runs or review decisions."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ..checks import require
from ..storage import canonical, digest, lines, read, write
from .session import guides


def freeze(source, dest, ids):
    require(ids and len(ids) == len(set(ids)), "select unique task IDs")
    require(not dest.exists() and not dest.is_symlink(), "pilot already exists")
    frozen = read(source / "frozen.json")
    require(digest((source / "sources.lock.json").read_bytes()) == frozen["source_lock"], "source drift")
    guides(source)
    tasks = {}
    for queue in sorted((source / "prompts").glob("*.jsonl")):
        for task in lines(queue):
            uid = task["task_id"]
            if uid in ids:
                require(digest(canonical(task)) == frozen["questions"][uid], "question changed")
                tasks[uid] = task
    require(tasks.keys() == set(ids), "missing task")
    paths = {"sources.lock.json", "target.lock.json"}
    for guide in read(source / "sources.lock.json"):
        paths.update(item["path"] for item in guide["files"])
        paths.add(guide["license_path"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / "batch"
        for name in sorted(paths):
            path = Path(name)
            require(
                not path.is_absolute()
                and ".." not in path.parts
                and (
                    name in ("sources.lock.json", "target.lock.json")
                    or path.parts[0] in ("skills", "licenses")
                ),
                "unexpected source file",
            )
            original = source / path
            require(
                original.resolve().is_relative_to(source.resolve()) and not original.is_symlink(),
                "unsafe path",
            )
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(original.read_bytes())
        guides(root)
        (root / "prompts").mkdir()
        (root / "prompts/queue.jsonl").write_bytes(b"".join(canonical(tasks[i]) + b"\n" for i in ids))
        write(
            root / "frozen.json",
            dict(source_lock=frozen["source_lock"], questions={i: frozen["questions"][i] for i in ids}),
        )
        root.rename(dest)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("ids", nargs="+")
    args = parser.parse_args()
    freeze(args.source, args.dest, args.ids)
    print(args.dest / "prompts/queue.jsonl")


if __name__ == "__main__":
    main()

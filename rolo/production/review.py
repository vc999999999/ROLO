"""Bind an editorial decision to the exact output, replay evidence and supervision."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path

from ..checks import require
from ..storage import digest, read, write

FILES = ("sample.json", "supervision.json", "audit.json")


def fingerprint(folder):
    return {name: digest((folder / name).read_bytes()) for name in FILES}


def record(batch, run, task_id, approved, reason, reviewer):
    require(run.isidentifier() and task_id.replace("-", "").isalnum(), "invalid review ID")
    folder = batch / "checked" / run / task_id
    row = read(folder / "audit.json")
    require(
        row["eligible"]
        and row["outcome_pass"]
        and row["replay_pass"]
        and row["route_pass"]
        and row["delivered"]
        and not row["baseline"],
        "ineligible attempt",
    )
    require(row["task_id"] == task_id and row["source_run"] == run, "wrong attempt")
    require(reason.strip() and reviewer.strip(), "missing decision rationale or reviewer")
    decision = dict(
        trace_id=run + "-" + task_id,
        approved=approved,
        reason=reason,
        reviewer=reviewer,
        reviewed_at=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        sha256=fingerprint(folder),
    )
    write(batch / "reviews" / run / (task_id + ".json"), decision)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("run")
    parser.add_argument("task_id")
    parser.add_argument("--reviewer", required=True)
    decision = parser.add_mutually_exclusive_group(required=True)
    decision.add_argument("--approve", metavar="REASON")
    decision.add_argument("--reject", metavar="REASON")
    args = parser.parse_args()
    record(
        args.batch,
        args.run,
        args.task_id,
        args.approve is not None,
        args.approve or args.reject,
        args.reviewer,
    )


if __name__ == "__main__":
    main()

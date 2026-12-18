"""Collect a frozen queue using an explicitly selected remote teacher."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import re
import threading
from urllib.parse import urlsplit

from ..checks import require
from ..inference import RemoteModel, is_fatal_remote_error
from ..sandbox import docker, image_id
from ..storage import canonical, digest, lines, read, write
from .judge import effective_check
from .privacy import check_text
from .session import LIMITS, guides, run


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("queue", type=Path)
    parser.add_argument("--run", required=True)
    parser.add_argument("--browser-image", default="rolo-batch:1")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--remote-url", default=os.getenv("ROLO_REMOTE_URL"))
    parser.add_argument("--remote-model", default=os.getenv("ROLO_REMOTE_MODEL"))
    parser.add_argument(
        "--provider",
        default=os.getenv("ROLO_REMOTE_PROVIDER"),
        help="Public provider name, never a private endpoint",
    )
    parser.add_argument("--remote-key-env", default="ROLO_REMOTE_API_KEY")
    parser.add_argument(
        "--expected-model",
        default=os.getenv("ROLO_EXPECTED_MODEL"),
        help="Reject any other response model, even if an API alias is requested",
    )
    parser.add_argument(
        "--protocol",
        choices=("responses", "chat-completions-sse"),
        default=os.getenv("ROLO_REMOTE_PROTOCOL"),
        help="Defaults to Responses at api.openai.com and Chat Completions SSE elsewhere",
    )
    parser.add_argument(
        "--max-tokens-field", choices=("max_tokens", "max_completion_tokens"), default="max_tokens"
    )
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent task workers, each with an isolated RemoteModel instance (default: 1)",
    )
    parser.add_argument(
        "--retry-failed",
        type=int,
        default=0,
        help="Retry an interrupted task up to N times after archiving partial evidence under _interrupted/",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue remaining tasks when a task exhausts retries (protocol/model errors still abort)",
    )
    parser.add_argument(
        "--transport-retries",
        type=int,
        default=2,
        help="Per-request transient HTTP/socket retries inside RemoteModel (default: 2)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the frozen inputs without creating a run or calling the API",
    )
    args = parser.parse_args(argv)
    if not args.dry_run and not all((args.remote_url, args.remote_model, args.provider)):
        parser.error("set --remote-url, --remote-model and --provider (or ROLO_REMOTE_*). No fallback.")
    require(0 < args.max_tokens < LIMITS["context_window"], "invalid token budget")
    require(
        args.workers >= 1 and args.retry_failed >= 0 and args.transport_retries >= 0,
        "invalid concurrency or retry options",
    )
    require(re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,48}", args.run), "invalid run name")
    root = args.batch / "runs" / args.run
    catalog = guides(args.batch)
    cases = lines(args.queue)
    frozen = read(args.batch / "frozen.json")
    require(
        frozen["source_lock"] == digest((args.batch / "sources.lock.json").read_bytes()), "catalog changed"
    )
    require(cases and len({t["task_id"] for t in cases}) == len(cases), "empty or duplicate tasks")
    for t in cases:
        require(
            re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]{0,49}", t["task_id"])
            and t["expected"] in [*catalog, None],
            "invalid task",
        )
        require(digest(canonical(t)) == frozen["questions"][t["task_id"]], "unfrozen task")
        effective_check(t)
    if args.provider:
        require(re.fullmatch(r"[\w][\w .-]{0,79}", args.provider), "use a public provider label")
    for label in (args.remote_model, args.expected_model, args.provider):
        if label is not None:
            require(
                label.strip() == label and label.isprintable() and len(label) <= 200, "invalid model label"
            )
            check_text(label.encode())
    if args.remote_url:
        check_text(urlsplit(args.remote_url).path.encode())
    url = urlsplit(args.remote_url or "")
    protocol = args.protocol or (
        "responses"
        if url.hostname == "api.openai.com" or url.path.rstrip("/").endswith("/responses")
        else "chat-completions-sse"
    )
    key = os.getenv(args.remote_key_env)

    def make_model():
        return RemoteModel(
            args.remote_model,
            args.remote_url,
            key,
            expected_model=args.expected_model,
            protocol=protocol,
            max_retries=args.transport_retries,
        )

    if args.remote_url:
        model = make_model()
    if args.dry_run:
        print(
            f"{len(cases)} tasks, {len(catalog)} guides, teacher={args.remote_model or 'unconfigured'}, "
            f"protocol={protocol if args.remote_url else 'unconfigured'}, no API calls"
        )
        return
    require(
        key or url.hostname in ("127.0.0.1", "localhost", "::1"),
        "missing API key in " + args.remote_key_env,
    )
    image = image_id()
    web = None
    if any(t.get("web") for t in cases):
        web = docker("image", "inspect", args.browser_image, "--format", "{{.Id}}").decode().strip()
    spec = dict(
        id=model.name, provider=args.provider, expected_model=args.expected_model, protocol=protocol
    )
    limits = dict(LIMITS, max_tokens=args.max_tokens, max_tokens_field=args.max_tokens_field)
    plan = dict(
        queue_sha256=digest(args.queue.read_bytes()),
        image=image,
        web=web,
        baseline=args.baseline,
        catalog_sha256=digest((args.batch / "sources.lock.json").read_bytes()),
        teacher=spec,
        endpoint_sha256=digest(model.url.encode()),
        limits=limits,
        routing="none" if args.baseline else "named_tools_or_skip",
        ids=[t["task_id"] for t in cases],
    )
    root.mkdir(parents=True, exist_ok=True)
    if (root / "plan.json").exists():
        require(read(root / "plan.json") == plan, "run configuration changed")
    else:
        write(root / "plan.json", plan)

    log_lock = threading.Lock()
    archive_lock = threading.Lock()
    abort = threading.Event()

    def log(task_id, message):
        with log_lock:
            print(f"[{task_id}] {message}", flush=True)

    def archive_interrupted(case):
        with archive_lock:
            holder = root / "_interrupted"
            holder.mkdir(exist_ok=True)
            k = 1
            while (holder / f"{case.name}-try{k}").exists():
                k += 1
            dest = holder / f"{case.name}-try{k}"
            case.rename(dest)
            return dest

    def execute_case(n, t):
        if abort.is_set():
            return None
        uid = t["task_id"]
        case = root / uid
        if (case / "result.json").exists():
            require(read(case / "task.json") == t, "task changed")
            return "cached"
        if case.exists():
            if args.retry_failed > 0 and (case / "interrupted.json").is_file():
                archive_interrupted(case)
            else:
                require(not case.exists(), "interrupted attempt retained, use a fresh run")
        max_attempts = args.retry_failed + 1
        for attempt_num in range(1, max_attempts + 1):
            if abort.is_set():
                return None
            suffix = f" (retry {attempt_num - 1}/{args.retry_failed})" if attempt_num > 1 else ""
            log(uid, f"{args.run} {n}/{len(cases)}{suffix}")
            worker_model = make_model()
            try:
                r = run(
                    case,
                    t,
                    worker_model,
                    web if t.get("web") else image,
                    catalog,
                    t["seed"],
                    baseline=args.baseline,
                    limits=limits,
                )
                log(uid, f"choice={r['selected']} delivered={r['delivered']} finish={r['finish']}")
                return "completed"
            except Exception as exc:
                if case.exists() and not (case / "interrupted.json").exists():
                    write(
                        case / "interrupted.json",
                        dict(error=type(exc).__name__, reason=str(exc)[:300], attempt=attempt_num),
                    )
                if is_fatal_remote_error(exc):
                    abort.set()
                    raise
                if attempt_num < max_attempts and not abort.is_set():
                    archived = archive_interrupted(case)
                    log(uid, f"attempt {attempt_num} failed ({type(exc).__name__}); archived to {archived.name}")
                    continue
                if args.continue_on_error:
                    log(uid, f"interrupted after {attempt_num} attempt(s): {type(exc).__name__}: {str(exc)[:160]}")
                    return "interrupted"
                abort.set()
                raise

    if args.workers == 1:
        for n, t in enumerate(cases, 1):
            execute_case(n, t)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(execute_case, n, t) for n, t in enumerate(cases, 1)]
            first_error = None
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
            if first_error is not None:
                raise first_error


if __name__ == "__main__":
    main()

"""Collect a frozen queue using an explicitly selected remote teacher."""

import argparse
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from ..checks import require
from ..inference import RemoteModel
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
        "--dry-run",
        action="store_true",
        help="Validate the frozen inputs without creating a run or calling the API",
    )
    args = parser.parse_args(argv)
    if not args.dry_run and not all((args.remote_url, args.remote_model, args.provider)):
        parser.error("set --remote-url, --remote-model and --provider (or ROLO_REMOTE_*). No fallback.")
    require(0 < args.max_tokens < LIMITS["context_window"], "invalid token budget")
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
    if args.remote_url:
        model = RemoteModel(
            args.remote_model, args.remote_url, key, expected_model=args.expected_model, protocol=protocol
        )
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
    for n, t in enumerate(cases, 1):
        case = root / t["task_id"]
        if (case / "result.json").exists():
            require(read(case / "task.json") == t, "task changed")
            continue
        require(not case.exists(), "interrupted attempt retained, use a fresh run")
        print(f"{args.run} {n}/{len(cases)} {case.name}", flush=True)
        try:
            r = run(
                case,
                t,
                model,
                web if t.get("web") else image,
                catalog,
                t["seed"],
                baseline=args.baseline,
                limits=limits,
            )
            print(f"  choice={r['selected']} delivered={r['delivered']} finish={r['finish']}", flush=True)
        except Exception as exc:
            write(case / "interrupted.json", dict(error=type(exc).__name__, reason=str(exc)[:300]))
            raise


if __name__ == "__main__":
    main()

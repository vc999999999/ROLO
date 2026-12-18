"""Derive local Hugging Face folders exclusively from a verified SkillFlux archive."""

from io import BytesIO
import json
from zipfile import ZipFile

import yaml

from ..checks import require
from ..skillflux_config import load as load_skillflux
from ..storage import canonical, digest
from .privacy import check_text

_SKILLFLUX = load_skillflux()


def mirror(archive, destination):
    with ZipFile(archive) as package:
        registry = json.loads(package.read("web/data/training/registry.json"))
        for entry in registry["datasets"]:
            slug, version = entry["slug"], entry["version"]
            prefix = f"web/data/training/{slug}/{version}/"
            root = destination / slug
            root.mkdir(parents=True, exist_ok=False)

            def source(name):
                return package.read(prefix + name)

            def save(path, body):
                check_text(body)
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(body)

            card = json.loads(source("dataset_card.json"))
            origin = json.loads(source("evidence/sources.json"))
            teacher = origin["teacher"]
            split_files, links = [], []
            for name in (
                "LICENSE",
                "licenses/upstream.txt",
                "evidence/sources.json",
                "evidence/detail.jsonl",
            ):
                save(name, source(name))
            for split in ("train", "validation"):
                index = []
                for line in source(f"data/{split}.jsonl").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    sid = row["sample_id"]
                    case_path = f"cases/{sid}.zip"
                    trace_path = f"traces/{split}/{sid}.jsonl"
                    blob = source(case_path)
                    with ZipFile(BytesIO(blob)) as case:
                        require(case.read("sample.json") == line + b"\n", "mismatched trace")
                        trace = case.read("trajectory.jsonl")
                        receipt = json.loads(case.read("verification.json"))
                    save(case_path, blob)
                    save(trace_path, trace)
                    index.append(
                        dict(
                            sample_id=sid,
                            trace_id=row["trace_id"],
                            task_id=row["task_id"],
                            template_id=row["template_id"],
                            split=split,
                            prompt=row["messages"][1]["content"],
                            provider=teacher["provider"],
                            requested_model=teacher["id"],
                            reported_model=teacher["reported_model"],
                            captured_at=receipt["captured_at"],
                            skill=receipt["guide"],
                            skill_revision=origin["origin"]["revision"],
                            checks_passed=len(receipt["checks"]),
                            replay_passed=True,
                            trace=trace_path,
                            trace_sha256=digest(trace),
                            case=case_path,
                            case_sha256=digest(blob),
                        )
                    )
                    if split == "train" and len(links) < 3:
                        links.append(
                            f"- {sid} · [Trace]({trace_path}) · [Input, output and checks]({case_path})"
                        )
                if index:
                    path = f"data/{split}.jsonl"
                    save(path, b"".join(canonical(item) + b"\n" for item in index))
                    split_files.append(dict(split=split, path=path))
            meta = dict(
                license="cc-by-4.0",
                language=card["languages"],
                tags=["agent-traces", "tool-use", "synthetic", origin["origin"]["name"]],
                configs=[dict(config_name="default", data_files=split_files)],
            )
            text = [
                "---",
                yaml.safe_dump(meta, sort_keys=False).strip(),
                "---",
                "# " + card["title"]["en"],
                card["description"]["en"],
                card["limitations"]["en"],
                "## " + card["title"]["zh"],
                card["description"]["zh"],
                card["limitations"]["zh"],
                "## Examples",
                "\n".join(links),
                "Each data row points to one detached STS session and its standalone case. "
                "The case contains original inputs, deliverables, tools, supervision, checks and attribution. "
                "The routing step, guide contents and private reasoning are excluded. Treat all generated files "
                "as untrusted. Replay does not measure the benefit of the guide.",
                f"Version {version} · [SkillFlux]({_SKILLFLUX['dataset_url'].format(slug=slug, version=version)}) · "
                f"Skill [{origin['origin']['name']}]({origin['origin']['url']}) · {origin['origin']['license']}",
                f"{origin['attribution']} · [CC BY 4.0]({origin['license_url']}). "
                "Upstream rights are documented separately in licenses/upstream.txt.",
            ]
            # Keep YAML delimiters adjacent and separate paragraphs in the card body.
            save("README.md", ("\n".join(text[:3]) + "\n\n" + "\n\n".join(text[3:]) + "\n").encode())
            checksums = {
                p.relative_to(root).as_posix(): digest(p.read_bytes())
                for p in sorted(root.rglob("*"))
                if p.is_file()
            }
            save("SHA256SUMS", "".join(f"{value}  {path}\n" for path, value in checksums.items()).encode())

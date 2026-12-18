"""Verify the signed SkillFlux ZIP with an independently pinned Ed25519 public key. No extraction."""

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import stat
from zipfile import ZipFile

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key

from ..skillflux_config import load as load_skillflux
from .examples import verify_case

_SKILLFLUX = load_skillflux()


def sha(data):
    return sha256(data).hexdigest()


def require(ok, error):
    if not ok:
        raise ValueError(error)


def verify(path, public_key, fingerprint):
    pub = public_key.read_bytes()
    require(sha(pub) == fingerprint, "public key fingerprint mismatch")
    key = load_pem_public_key(pub)
    require(isinstance(key, Ed25519PublicKey), "expected Ed25519 public key")
    key.verify(path.with_suffix(".zip.sig").read_bytes(), path.read_bytes())
    trust = "web/data/training-trust.json"
    registry = "web/data/training/registry.json"
    expected = {trust, registry}
    seen = set()
    totals = {}
    with ZipFile(path) as z:
        names = z.namelist()
        require(len(names) == len({n.casefold() for n in names}), "ambiguous member name")
        for item in z.infolist():
            parts = PurePosixPath(item.filename)
            require(
                not parts.is_absolute()
                and ".." not in parts.parts
                and re.fullmatch(r"web/data/[A-Za-z0-9_\-./]+", item.filename)
                and str(parts) == item.filename
                and not stat.S_ISLNK(item.external_attr >> 16),
                "unsafe archive member",
            )
        keys = json.loads(z.read(trust))["keys"]
        require(
            len(keys) == 1 and keys[0]["public_key"].encode() == pub and not keys[0]["revoked"],
            "untrusted key",
        )
        registry_data = json.loads(z.read(registry))
        require(
            registry_data["schema_version"] == 2 and registry_data["datasets"], "empty or wrong catalog"
        )
        for item in registry_data["datasets"]:
            slug = item["slug"]
            prefix = "web/data/training/" + slug + "/" + item["version"] + "/"
            require(
                slug not in totals
                and item["distribution_authorized"] is True
                and item["review_status"] == "approved"
                and item["public_scope"] == "public",
                "not approved",
            )
            raw = z.read(prefix + "manifest.json")
            require(sha(raw) == item["manifest_sha256"], "manifest digest")
            key.verify(z.read(prefix + "manifest.sig"), raw)
            expected.update([prefix + "manifest.json", prefix + "manifest.sig"])
            m = json.loads(raw)
            require(
                m["slug"] == slug
                and m["version"] == item["version"]
                and m["signing_key_id"] == keys[0]["id"]
                and m["license"] == "CC-BY-4.0"
                and m["view"] == "skill_distilled"
                and not m["requires_original_skill"]
                and m["data_mode"] == "production",
                "unexpected release identity",
            )
            for record in m["files"]:
                name = prefix + record["path"]
                require(
                    name not in expected and record["authorized"] is True, "duplicate or unauthorized file"
                )
                content = z.read(name)
                require(
                    len(content) == record["bytes"] and sha(content) == record["sha256"], "bad member hash"
                )
                expected.add(name)

            def rows(rel):
                return [json.loads(line) for line in z.read(prefix + rel).splitlines() if line.strip()]

            group = set()
            samples_by_id, labels_by_id = {}, {}
            summary = {}
            for split in ("train", "validation"):
                samples = rows("data/" + split + ".jsonl")
                labels = rows("labels/" + ("supervision" if split == "train" else split) + ".jsonl")
                ids = {r["sample_id"] for r in samples}
                require(
                    len(ids) == len(samples) == len(labels) == m["splits"][split]["unique_samples"]
                    and ids == {r["sample_id"] for r in labels}
                    and ids.isdisjoint(seen)
                    and all(r["split"] == split and not r["fixture"] for r in samples),
                    "split join mismatch",
                )
                seen.update(ids)
                group.update(ids)
                samples_by_id.update({s["sample_id"]: s for s in samples})
                labels_by_id.update({s["sample_id"]: s for s in labels})
                summary[split] = len(ids)
            for rel in ("inputs/tasks.jsonl", "evidence/detail.jsonl"):
                records = rows(rel)
                require(
                    group == {r["sample_id"] for r in records} and len(group) == len(records),
                    "missing provenance",
                )
            inputs = {s["sample_id"]: s["files_base64"] for s in rows("inputs/tasks.jsonl")}
            sources = json.loads(z.read(prefix + "evidence/sources.json"))
            require(
                {n for n in names if n.startswith(prefix + "cases/")}
                == {prefix + "cases/" + sid + ".zip" for sid in group},
                "case list differs",
            )
            for detail in rows("evidence/detail.jsonl"):
                sid = detail["sample_id"]
                sample = samples_by_id[sid]
                require(
                    detail["teacher"] == sources["teacher"]
                    and detail["origin"] == sources["origin"]
                    and detail["review_ref"] == sources["review_ref"] == item["review_ref"]
                    and detail["split"] == sample["split"]
                    and detail["trace_id"] == sample["trace_id"],
                    "teacher or evidence mismatch",
                )
                verify_case(
                    z.read(prefix + "cases/" + sid + ".zip"), sample, labels_by_id[sid], inputs[sid], detail
                )
            preview = rows("data/preview.jsonl")
            require(
                0 < len(preview) <= 3
                and all(s["split"] == "train" and s == samples_by_id[s["sample_id"]] for s in preview),
                "invalid preview",
            )
            trace_ids = {row["trace_id"] for row in preview}
            lineage = rows("evidence/lineage.jsonl")
            require(
                len(lineage) == summary["train"] and len({v["sample_id"] for v in lineage}) == len(lineage),
                "lineage count differs",
            )
            for row in lineage:
                sample = samples_by_id[row["sample_id"]]
                trace = sample["trace_id"]
                url = _SKILLFLUX["trace_url"].format(trace_id=trace) if trace in trace_ids else None
                require(
                    sample["split"] == "train" and row["trace_id"] == trace and row["trace_url"] == url,
                    "wrong trace link",
                )
            loader = json.loads(z.read(prefix + "reports/loader.json"))
            require(
                loader["preparation"]["splits"] == summary
                and not loader["preparation"]["rejected"]
                and loader["reader"]["optimizer_steps"] == 0
                and not loader["reader"]["weights_loaded"],
                "reader evidence",
            )
            totals[slug] = summary
        require(expected == set(names), "unlisted or missing archive members")
    return dict(
        datasets=totals, samples=len(seen), files=len(expected), archive_sha256=sha(path.read_bytes())
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--fingerprint", required=True, help="SHA-256 of the exact public PEM file")
    args = parser.parse_args()
    print(json.dumps(verify(args.zip, args.key, args.fingerprint), indent=2))


if __name__ == "__main__":
    main()

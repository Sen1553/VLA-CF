"""Small provenance and serialization helpers; no model imports."""

import hashlib
import json
import os
from pathlib import Path


def preference_fingerprint(directory):
    """Bind a run to all source manifests, annotations, matches and pair indices."""
    digest = hashlib.sha256()
    for name in ("manifest.json", "episodes.jsonl", "windows.jsonl", "matches.jsonl", "pairs.jsonl"):
        digest.update(name.encode("ascii") + b"\0")
        with (Path(directory) / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(str(temporary), str(path))

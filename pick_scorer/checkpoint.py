"""Atomic NPZ checkpoints with explicit JSON structure, without pickle."""

import json
import os
from pathlib import Path

import numpy as np


def save_checkpoint(path, params, optimizer, metadata):
    arrays = {}

    def encode(value):
        if isinstance(value, dict):
            return {"kind": "dict", "items": [[key, encode(item)] for key, item in value.items()]}
        if isinstance(value, list):
            return {"kind": "list", "items": [encode(item) for item in value]}
        key = "array_{}".format(len(arrays))
        arrays[key] = np.asarray(value)
        return {"kind": "array", "key": key}

    tree = encode({"params": params, "optimizer": optimizer})
    envelope = {"schema": "pick_scorer_checkpoint_v1", "tree": tree, "metadata": metadata}
    arrays["metadata_json"] = np.frombuffer(json.dumps(envelope, allow_nan=False).encode("utf-8"), dtype=np.uint8)
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    os.replace(str(temporary), str(path))


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as archive:
        envelope = json.loads(archive["metadata_json"].tobytes().decode("utf-8"))
        if envelope.get("schema") != "pick_scorer_checkpoint_v1":
            raise ValueError("Unsupported scorer checkpoint")

        def decode(node):
            if node["kind"] == "dict":
                return {key: decode(value) for key, value in node["items"]}
            if node["kind"] == "list":
                return [decode(value) for value in node["items"]]
            if node["kind"] == "array":
                return archive[node["key"]].copy()
            raise ValueError("Invalid checkpoint tree node")

        tree = decode(envelope["tree"])
    return tree["params"], tree["optimizer"], envelope["metadata"]

"""Compare saved normal/ablated evaluations without a model, GPU or feature cache."""

import argparse
from pathlib import Path

from .common import read_json, read_jsonl
from .reporting import format_comparison, pair_fingerprint


def load_evaluation(path):
    path = Path(path)
    result = read_json(path)
    # Older evaluation JSONs did not record a pair fingerprint. If their
    # companion scores exist, verify them and recover the pair-set identity.
    predictions = path.with_name(path.stem + "_pairs.jsonl")
    if predictions.is_file():
        records = read_jsonl(predictions)
        if len(records) != result["metrics"]["count"]:
            raise ValueError("{}: pair score count differs from metrics".format(path))
        actual = pair_fingerprint(records)
        expected = result.get("pair_set_sha256")
        if expected is not None and expected != actual:
            raise ValueError("{}: pair score provenance differs from metrics".format(path))
        result["pair_set_sha256"] = actual
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, required=True, help="Normal evaluation JSON")
    parser.add_argument("--ablated", type=Path, required=True, help="Same checkpoint evaluated with --ablate-actions")
    args = parser.parse_args(argv)
    print(format_comparison(load_evaluation(args.full), load_evaluation(args.ablated)))


if __name__ == "__main__":
    main()

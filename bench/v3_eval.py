"""Score a V3 corpus with an explicitly selected checkout of the analyzer."""

import argparse
import json
import sys
from pathlib import Path

from motion_corpus import BENCH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=("qt", "browser"))
    parser.add_argument(
        "--package",
        required=True,
        type=Path,
        help="directory containing the pinned motionspec package",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    package = args.package.resolve()
    sys.path.insert(0, str(package))
    import motionspec

    if Path(motionspec.__file__).resolve().parent != package / "motionspec":
        raise RuntimeError("the analyzer was imported from a different checkout")
    from analyzer_eval import evaluate

    result = evaluate(args.source, "v3-test", BENCH / "corpus" / f"{args.source}-v3-test.zip")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf8"
    )
    print(args.source, result["summary"])


if __name__ == "__main__":
    main()

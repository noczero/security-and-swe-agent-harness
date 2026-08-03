"""Detect and redact PII in text. CPU only, no network.

    uv run --frozen python scripts/redact.py --text "김철수는 010-2345-6789 입니다"
    uv run --frozen python scripts/redact.py --file notes.txt --json
    cat notes.txt | uv run --frozen python scripts/redact.py

Both guarantees the brief asks for are enforced here rather than described.

**No network.** `HF_HUB_OFFLINE` is set before transformers is imported, so any
attempt to reach the hub raises instead of silently succeeding on a machine that
happens to have connectivity. The weights load from a local directory.

**No accelerator.** The device is CPU, unconditionally. There is no flag to
change it: the claim is that this runs GPU-free, and a switch that quietly
promotes it to MPS would make the claim untestable.

Offsets are returned against the **NFC-normalised** text, which is also what
`text` in the output contains. Normalisation can change character indices, so
returning offsets against the caller's original string would be wrong whenever
the two differ.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Set before any transformers import — afterwards it has no effect.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pii.encoding import redact
from pii.model import load_trained, predict
from pii.schema import normalise

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT / "models" / "pii-xlmr"


def read_inputs(args) -> list[str]:
    if args.text:
        return list(args.text)
    if args.file:
        return [line for line in args.file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if sys.stdin.isatty():
        raise SystemExit("nothing to redact: pass --text, --file, or pipe text on stdin")
    return [line for line in sys.stdin.read().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and redact PII. CPU only, no network.")
    parser.add_argument("--text", action="append", help="text to redact; repeatable")
    parser.add_argument("--file", type=Path, help="file to redact, one sentence per line")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if not args.weights.exists():
        raise SystemExit(
            f"no weights at {args.weights} — run `uv run --frozen python scripts/train_pii.py` first"
        )

    texts = read_inputs(args)
    model, tokenizer = load_trained(args.weights, device="cpu")

    started = time.perf_counter()
    all_spans = predict(texts, model, tokenizer, device="cpu", batch_size=args.batch_size)
    elapsed_ms = (time.perf_counter() - started) * 1000

    results = []
    for text, spans in zip(texts, all_spans):
        normalised = normalise(text)
        results.append(
            {
                "text": normalised,
                "spans": [
                    {"start": s.start, "end": s.end, "label": s.label, "text": s.text_from(normalised)}
                    for s in spans
                ],
                "redacted": redact(normalised, spans),
            }
        )

    per_sentence = elapsed_ms / max(len(texts), 1)
    if args.json:
        print(json.dumps(
            {"device": "cpu", "ms_per_sentence": round(per_sentence, 2), "results": results},
            indent=2,
            ensure_ascii=False,
        ))
    else:
        for result in results:
            print(result["text"])
            print(f"  -> {result['redacted']}")
            for span in result["spans"]:
                print(f"     [{span['start']:>3}:{span['end']:<3}] {span['label']:<8} {span['text']}")
            print()
        print(f"{len(texts)} sentence(s) on CPU, {per_sentence:.1f} ms/sentence", file=sys.stderr)


if __name__ == "__main__":
    main()

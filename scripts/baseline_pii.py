"""Zero-shot off-the-shelf baseline: GLiNER2 PII, scored with our scorer.

    uv run --frozen python scripts/baseline_pii.py

`fastino/gliner2-privacy-filter-PII-multi` was rejected as a fine-tuning target
because it represents spans at **word** level: for `김민수는` it can only emit the
whole eojeol, so the gold span `김민수` is not expressible at all. That is what
makes it a useful baseline rather than a strawman — it shows the size of the gap
this work fills, measured rather than asserted.

Three things keep the comparison fair:

- **Our scorer, not theirs.** Both models are measured by the same instrument on
  the same sets, so the numbers are comparable.
- **Strict and relaxed, side by side.** Exact-span alone would punish it for an
  architectural limit; overlap alone would hide the limit. The gap between them
  *is* the finding.
- **Per type and per bucket.** It is expected to look healthy on EMAIL and PHONE
  — which are whitespace-delimited — and to collapse on Korean PER and ADDRESS.
  A single blended F1 would average those two facts into one meaningless number.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pii.corpora import load_few_nerd, load_klue_ner
from pii.datasets import build
from pii.model import load_trained
from pii.model import predict as ours_predict
from pii.schema import Span, normalise, resolve_overlaps
from pii.scoring import Example, as_dict, render, render_comparison, score

ROOT = Path(__file__).resolve().parent.parent
MODEL = "fastino/gliner2-privacy-filter-PII-multi"
DEFAULT_OUT = ROOT / "results" / "pii"

# Its documented vocabulary mapped onto our seven. `organization` and `company`
# are NOT in the checkpoint's 42 labels — GLiNER2 accepts arbitrary label strings,
# so they are prompted anyway. That is deliberately generous: if the baseline can
# find organisations out of vocabulary, it should get the credit.
PROMPTS = {
    "PER": ["person", "full_name", "first_name", "last_name"],
    "RRN": ["national_id_number", "government_id"],
    "PHONE": ["phone_number"],
    "EMAIL": ["email"],
    "ADDRESS": ["address", "street_address"],
    "CARD": ["payment_card", "card_number"],
    "ORG": ["organization", "company"],
}

# Labels it supports that we deliberately do not consume, and why. Dropping them
# silently would look like an oversight; force-fitting them would manufacture
# false positives, which is the same reasoning that dropped KLUE's `LC`.
NOT_CONSUMED = {
    "city / state_or_region / postal_code / country": (
        "components of a location, not a street address; mapping them onto ADDRESS "
        "would count a bare city name as a hit against a gold full address"
    ),
    "date_of_birth / sensitive_date / document_date / expiration_date / transaction_date": "dates are not a scored type",
    "passport_number / drivers_license_number / license_number / tax_id / tax_number": "not scored types; RRN is specifically the Korean resident registration number",
    "bank_account / account_number / routing_number / iban / card_expiry / card_cvv": "not scored types",
    "username / ip_address / account_id / sensitive_account_id": "not scored types",
    "password / secret / api_key / access_token / recovery_code": "credentials, not scored types",
}

LABEL_TO_TYPE = {prompt: entity for entity, prompts in PROMPTS.items() for prompt in prompts}
ALL_PROMPTS = list(LABEL_TO_TYPE)


def to_spans(text: str, result: dict) -> list[Span]:
    """GLiNER2 output -> our character spans.

    `include_spans=True` gives offsets directly. Where it does not, the fallback
    is `str.find`, which is ambiguous for a repeated entity — one more reason
    this model could not have met our metric as a fine-tuning target.
    """
    spans: list[Span] = []
    for label, found in (result.get("entities") or {}).items():
        entity = LABEL_TO_TYPE.get(label)
        if entity is None:
            continue
        for item in found:
            if isinstance(item, dict) and item.get("start") is not None:
                start, end = int(item["start"]), int(item["end"])
            else:
                surface = item["text"] if isinstance(item, dict) else str(item)
                start = text.find(surface)
                if start < 0:
                    continue
                end = start + len(surface)
            if 0 <= start < end <= len(text):
                spans.append(Span(start, end, entity))

    # Its labels overlap ours many-to-one (`person` and `full_name` hit the same
    # string), so dedupe and resolve with the same priority rule we apply to our
    # own output. Leaving duplicates in would destroy its precision unfairly.
    return resolve_overlaps(sorted(set(spans), key=lambda s: (s.start, s.end)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gen-size", type=int, default=800)
    parser.add_argument("--switched-size", type=int, default=600)
    parser.add_argument("--corpus-limit", type=int, default=4000)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="cap sentences per split (0 = all)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--ours",
        type=Path,
        default=ROOT / "models" / "pii-xlmr",
        help="our trained weights, scored on the same sentences for a head-to-head",
    )
    args = parser.parse_args()

    from gliner2 import GLiNER2

    corpus_rows = []
    if args.corpus_limit > 0:
        corpus_rows = load_klue_ner(limit=args.corpus_limit) + load_few_nerd(limit=args.corpus_limit)

    splits = build(
        n_train=10,  # unused here; the baseline is never trained
        n_dev=10,
        n_gen=args.gen_size,
        n_switched=args.switched_size,
        seed=args.seed,
        corpus_rows=corpus_rows or None,
    )

    print(f"loading {MODEL} ...", flush=True)
    model = GLiNER2.from_pretrained(MODEL)

    ours_model = ours_tokenizer = None
    if args.ours and args.ours.exists():
        ours_model, ours_tokenizer = load_trained(args.ours, device="cpu")
        print(f"also scoring our model from {args.ours}", flush=True)
    else:
        print(f"no trained weights at {args.ours} — reporting the baseline alone", flush=True)

    reports: dict[str, dict] = {}
    ours: dict[str, dict] = {}
    latencies: dict[str, float] = {}
    for name in ("gen", "switched", "real"):
        if name not in splits:
            continue
        examples = splits[name].examples
        if args.limit:
            examples = examples[: args.limit]

        scored: list[Example] = []
        started = time.perf_counter()
        for index, example in enumerate(examples):
            text = normalise(example.text)
            result = model.extract_entities(text, ALL_PROMPTS, threshold=args.threshold, include_spans=True)
            scored.append(Example(gold=example.spans, predicted=to_spans(text, result), bucket=example.bucket))
            if (index + 1) % 200 == 0:
                print(f"  {name}: {index + 1}/{len(examples)}", flush=True)
        latencies[name] = round((time.perf_counter() - started) / max(len(examples), 1) * 1000, 1)

        reports[name] = {"strict": score(scored), "overlap": score(scored, match="overlap")}
        print(f"{name:9s} strict micro-F1 {reports[name]['strict'].micro_f1:.4f} · "
              f"relaxed {reports[name]['overlap'].micro_f1:.4f} "
              f"({reports[name]['strict'].overall.gold} gold spans, {latencies[name]} ms/sentence)",
              flush=True)

        # Our model on the *same sentences*, scored both ways. Without this the
        # comparison would set our strict number against the baseline's relaxed
        # one, which flatters us: the baseline's whole story is that it finds
        # entities and cuts them in the wrong place.
        if ours_model is not None:
            predicted = ours_predict([normalise(e.text) for e in examples], ours_model, ours_tokenizer)
            mine = [
                Example(gold=e.spans, predicted=p, bucket=e.bucket)
                for e, p in zip(examples, predicted)
            ]
            ours[name] = {"strict": score(mine), "overlap": score(mine, match="overlap")}
            print(f"{'  ours':9s} strict micro-F1 {ours[name]['strict'].micro_f1:.4f} · "
                  f"relaxed {ours[name]['overlap'].micro_f1:.4f}", flush=True)

    payload = {
        "model": MODEL,
        "threshold": args.threshold,
        "seed": args.seed,
        "prompt_labels": PROMPTS,
        "labels_not_consumed": NOT_CONSUMED,
        "ms_per_sentence": latencies,
        "results": {
            name: {"strict": as_dict(modes["strict"]), "overlap": as_dict(modes["overlap"])}
            for name, modes in reports.items()
        },
        "ours": {
            name: {"strict": as_dict(modes["strict"]), "overlap": as_dict(modes["overlap"])}
            for name, modes in ours.items()
        },
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "baseline.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    (args.out / "BASELINE.md").write_text(build_report(payload, reports, ours))
    print(f"\nwrote {args.out / 'baseline.json'} and {args.out / 'BASELINE.md'}")


def build_report(payload: dict, reports: dict, ours: dict) -> str:
    lines = [
        "# Off-the-shelf baseline — GLiNER2 PII, zero-shot",
        "",
        f"`{payload['model']}`, threshold {payload['threshold']}, no fine-tuning, "
        "scored with our own character-span scorer on our own evaluation sets.",
        "",
        "## Why this model, and why it is not a strawman",
        "",
        "It was rejected as a fine-tuning target for an architectural reason, not a quality one: "
        "GLiNER2 represents spans at **word** level. For `김민수는` the only emittable span is the "
        "whole eojeol, so the gold `김민수` is not expressible at all. Scoring it strictly alone "
        "would therefore measure that limit and call it model quality — which is why both strict "
        "and relaxed numbers appear below, and why the *gap between them* is the actual finding.",
        "",
        "## Strict versus relaxed",
        "",
        "| set | strict micro-F1 | relaxed micro-F1 | gap | gold spans |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, modes in reports.items():
        strict, overlap = modes["strict"], modes["overlap"]
        lines.append(
            f"| **{name}** | {strict.micro_f1:.4f} | {overlap.micro_f1:.4f} | "
            f"{overlap.micro_f1 - strict.micro_f1:+.4f} | {strict.overall.gold} |"
        )

    lines += [
        "",
        "Strict requires both offsets exact — the rule the hidden evaluation applies. Relaxed "
        "requires only that a predicted span of the right type overlaps the gold one, matched "
        "one-to-one. A large gap means the entity was *found* but *cut in the wrong place*.",
        "",
    ]

    if ours:
        lines += [
            "## Head to head",
            "",
            "Both models, both metrics, the same sentences, the same scorer. Setting our strict "
            "number against the baseline's relaxed one would flatter us — the baseline's whole "
            "story is that it *finds* entities and cuts them in the wrong place, so it has to be "
            "given credit for the finding before it is charged for the cutting.",
            "",
            "| set | metric | GLiNER2 zero-shot | ours (fine-tuned) | difference |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for name in reports:
            if name not in ours:
                continue
            for mode, label in (("strict", "strict (graded)"), ("overlap", "relaxed")):
                base = reports[name][mode].micro_f1
                mine = ours[name][mode].micro_f1
                lines.append(
                    f"| `{name}` | {label} | {base:.4f} | **{mine:.4f}** | {mine - base:+.4f} |"
                )
        lines += [
            "",
            "The strict column is the one the brief grades. The relaxed column is the honest "
            "control: where the difference there is small, we did not find more entities than the "
            "off-the-shelf model — we cut them correctly, which is exactly what the exact-span "
            "metric rewards and what the Hangul pre-split was built to make possible.",
            "",
        ]

    lines += [
        "",
        render_comparison({f"{n} (strict)": m["strict"] for n, m in reports.items()},
                          title="Strict — per type and per bucket"),
        "",
        render_comparison({f"{n} (relaxed)": m["overlap"] for n, m in reports.items()},
                          title="Relaxed — per type and per bucket"),
        "",
        "## Label mapping",
        "",
        "Its 42 labels prompted for each of our seven types:",
        "",
        "| our type | prompted as |",
        "| --- | --- |",
    ]
    for entity, prompts in payload["prompt_labels"].items():
        note = ""
        if entity == "ORG":
            note = " — *not in the checkpoint's documented vocabulary; prompted anyway, since GLiNER2 accepts arbitrary labels and the baseline should get the credit if it can find them*"
        lines.append(f"| `{entity}` | " + ", ".join(f"`{p}`" for p in prompts) + note + " |")

    lines += [
        "",
        "Labels it supports that we deliberately do **not** consume:",
        "",
        "| labels | why not |",
        "| --- | --- |",
    ]
    for labels, reason in payload["labels_not_consumed"].items():
        lines.append(f"| `{labels}` | {reason} |")

    lines += [
        "",
        "Dropping `city`/`postal_code` rather than folding them into `ADDRESS` is the same "
        "decision made for KLUE's `LC` tag when building the training data: a city name is not a "
        "street address, and mapping it would manufacture false positives on both sides.",
        "",
        "## Cost",
        "",
        "- CPU inference: " + ", ".join(f"{v} ms/sentence on `{k}`" for k, v in payload["ms_per_sentence"].items()),
        "",
        "## Reproducing this",
        "",
        "```bash",
        "uv run --frozen python scripts/baseline_pii.py",
        "```",
        "",
        "## Per-set detail",
        "",
    ]
    for name, modes in reports.items():
        lines += [render(modes["strict"], title=f"`{name}` — strict"), ""]
        lines += [render(modes["overlap"], title=f"`{name}` — relaxed"), ""]

    return "\n".join(lines)


if __name__ == "__main__":
    main()

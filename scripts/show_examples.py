"""Print real rows from the dataset, and what the model actually receives.

    uv run --frozen python scripts/show_examples.py
    uv run --frozen python scripts/show_examples.py --corpus   # also fetch real corpus rows

Written because the data card describes the *rules* the generator follows, and
rules are hard to check against. These are actual rows from the shipped
configuration, regenerated on demand rather than pasted in and left to rot.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pii.encoding import encode
from pii.schema import LABELS, Span, presplit, spans_to_bio
from pii.synth import GEN_SCAFFOLDS, TEST_SCAFFOLDS, Pools, Synthesiser

GENERATORS = [
    "korean_person", "korean_rrn", "korean_phone", "korean_address",
    "korean_card", "korean_org", "english_person", "english_email",
    "english_card", "english_org", "code_switched", "hard_negative",
]


def show(example, label_width: int = 17) -> None:
    spans = "  ".join(
        f"{s.label}={example.text[s.start : s.end]!r} @{s.start}:{s.end}" for s in example.spans
    )
    print(f"  {example.text}")
    print(f"  {'':>{0}}-> {spans or 'no spans — this sentence contains no PII'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", action="store_true", help="also fetch real corpus rows (network)")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    train_pools, gen_pools, test_pools = Pools.split(seed=0, widen_train=True)
    synth = Synthesiser(train_pools, seed=args.seed)

    print("=" * 76)
    print("1. TRAINING POSITIVES — our generator, training pools, training frames")
    print("=" * 76)
    for maker in GENERATORS:
        print(f"\n[{maker}]")
        for _ in range(2):
            show(getattr(synth, maker)())

    print()
    print("=" * 76)
    print("2. TRAINING NEGATIVES — digits and prose with no PII, gold spans empty")
    print("=" * 76)
    print("\n[numeric — deliberately confusable: order numbers are RRN-shaped]")
    for example in synth.distractors(6):
        show(example)
    print("\n[prose — built, measured, and NOT used: it made SWITCHED worse by 0.166]")
    for example in synth.text_distractors(3):
        show(example)

    print()
    print("=" * 76)
    print("3. HELD-OUT SETS — different entity pools AND different sentence frames")
    print("=" * 76)
    # Seed offsets mirror datasets.build(): +2 for gen, +4 for test. Using one seed
    # for both makes them emit identical RRNs and card numbers, since those are
    # generated from the stream rather than drawn from a pool — which would suggest
    # an overlap between the two sets that does not exist.
    for name, pools, indices, offset in (
        ("gen", gen_pools, GEN_SCAFFOLDS, 2),
        ("test", test_pools, TEST_SCAFFOLDS, 4),
    ):
        held = Synthesiser(pools, seed=args.seed + offset, scaffold_indices=indices)
        print(f"\n[{name} — frames {tuple(indices)}, pool partition {'2nd' if name == 'gen' else '3rd'}]")
        for maker in GENERATORS[:6]:
            show(getattr(held, maker)())

    print()
    print("=" * 76)
    print("4. WHAT THE MODEL ACTUALLY RECEIVES")
    print("=" * 76)
    text = "김철수는 010-2345-6789 로 연락 주세요"
    spans = [Span(0, 3, "PER"), Span(5, 18, "PHONE")]
    print(f"\nraw text : {text}")
    print(f"gold     : {[(s.start, s.end, s.label) for s in spans]}")

    units = presplit(text)
    words = [text[a:b] for a, b in units]
    tags = spans_to_bio(units, spans)
    print("\nstep 1 — pre-split into tagging units, one per Hangul syllable.")
    print("         This is what makes a span that stops before the particle representable.")
    print(f"  units : {words}")
    print(f"  BIO   : {tags}")

    from pii.model import load_tokenizer

    tokenizer = load_tokenizer()
    encoded = encode(text, spans, tokenizer)
    print("\nstep 2 — tokenize the units, and supervise only each unit's FIRST subword.")
    print("         -100 is torch's ignore_index: those positions contribute no loss.")
    print(f"\n  {'subword':<12} {'input_id':>9} {'label_id':>9}  label")
    for token, token_id, label in zip(
        tokenizer.convert_ids_to_tokens(encoded["input_ids"]),
        encoded["input_ids"],
        encoded["labels"],
    ):
        name = "(ignored)" if label == -100 else LABELS[label]
        print(f"  {token:<12} {token_id:>9} {label:>9}  {name}")

    print("\n  Note the lone '▁' tokens carrying labels. SentencePiece emits one for the space")
    print("  before a unit, so a unit's first subword is often '▁' rather than its text. This is")
    print("  exactly why labels ride on units and offsets are never read from the tokenizer —")
    print("  trusting `return_offsets_mapping` here scored a correct model 0/6 in testing.")

    if args.corpus:
        from pii.corpora import load_few_nerd, load_klue_ner

        print()
        print("=" * 76)
        print("5. REAL CORPUS ROWS — KLUE-NER and Few-NERD, PER/ORG only")
        print("=" * 76)
        for name, loader in (("KLUE-NER", load_klue_ner), ("Few-NERD", load_few_nerd)):
            print(f"\n[{name}]")
            for row in [r for r in loader(limit=400) if r.spans][:3]:
                show(row)


if __name__ == "__main__":
    main()

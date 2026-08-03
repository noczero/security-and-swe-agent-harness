"""The four evaluation sets, and the separations that make them mean something.

The easy path — hold out a slice of the training generator — measures how well
the model memorised our templates. The pipeline proof demonstrated exactly that,
scoring a perfect F1 within one short run over four scaffolds.

So the headline sets are built from things training never saw:

- **DEV** — same generator, same pools, same scaffolds. Reported, and explicitly
  labelled optimistic. Useful only for spotting a broken run.
- **GEN** — held-out entity pools *and* held-out sentence scaffolds. A high score
  here means entities were learned rather than frames memorised.
- **REAL** — public corpus rows quarantined from training, verified against the
  recorded manifest. The closest proxy available for the hidden set.
- **SWITCHED** — code-switched sentences, built by us because no public
  English-Korean benchmark exists. We are both author and examiner of it, which
  is a limitation the data card should state plainly.
"""

from __future__ import annotations

from dataclasses import dataclass

from pii.corpora import quarantine
from pii.synth import Pools, Synthesiser

TRAIN_SCAFFOLDS, HELDOUT_SCAFFOLDS = 0, 1


@dataclass
class Split:
    name: str
    examples: list
    optimistic: bool = False
    note: str = ""

    def __len__(self) -> int:
        return len(self.examples)


def build(
    n_train: int = 6000,
    n_dev: int = 400,
    n_gen: int = 600,
    n_switched: int = 400,
    seed: int = 0,
    corpus_rows: list | None = None,
) -> dict[str, Split]:
    """Build train and the four evaluation splits.

    Train and DEV share pools and scaffolds; GEN shares neither. That single
    difference is what the whole protocol rests on.
    """
    train_pools, heldout_pools = Pools.split(seed=seed)

    train_synth = Synthesiser(train_pools, seed=seed, scaffold_half=TRAIN_SCAFFOLDS)
    dev_synth = Synthesiser(train_pools, seed=seed + 1, scaffold_half=TRAIN_SCAFFOLDS)
    gen_synth = Synthesiser(heldout_pools, seed=seed + 2, scaffold_half=HELDOUT_SCAFFOLDS)
    switched_synth = Synthesiser(heldout_pools, seed=seed + 3, scaffold_half=HELDOUT_SCAFFOLDS)

    splits = {
        "train": Split("train", train_synth.generate(n_train)),
        "dev": Split(
            "dev",
            dev_synth.generate(n_dev),
            optimistic=True,
            note="Same pools and scaffolds as training. Measures memorisation as much as skill.",
        ),
        "gen": Split(
            "gen",
            gen_synth.generate(n_gen),
            note="Held-out entity pools and held-out scaffolds; nothing here was seen in training.",
        ),
        "switched": Split(
            "switched",
            [e for e in (switched_synth.code_switched() for _ in range(n_switched))],
            note="Built by us; no public EN-KO code-switched NER benchmark exists.",
        ),
    }

    if corpus_rows is not None:
        corpus_train, corpus_held, manifest = quarantine(corpus_rows, holdout=0.2, seed=seed)
        splits["train"].examples.extend(corpus_train)
        splits["real"] = Split(
            "real",
            corpus_held,
            note=f"Public corpus rows quarantined from training; manifest records {manifest['n_held_out']} held-out indices.",
        )
        splits["_manifest"] = Split("_manifest", [], note=str(manifest))

    return splits


def leakage_report(splits: dict[str, Split]) -> dict:
    """Entity surfaces shared between train and each evaluation split.

    An empty intersection for GEN is the claim the protocol makes; this is what
    turns it from a promise into a check.
    """

    def surfaces(split: Split) -> set[str]:
        return {s.text_from(e.text) for e in split.examples for s in e.spans}

    train = surfaces(splits["train"])
    return {
        name: sorted(train & surfaces(split))
        for name, split in splits.items()
        if name not in ("train", "_manifest")
    }


def support(splits: dict[str, Split]) -> dict[str, dict[str, dict[str, int]]]:
    """Per-split, per-bucket, per-type gold counts.

    Reported so a thin type is visible *before* anyone quotes a rate about it.
    """
    out: dict = {}
    for name, split in splits.items():
        if name == "_manifest":
            continue
        buckets: dict = {}
        for example in split.examples:
            bucket = buckets.setdefault(example.bucket, {})
            for span in example.spans:
                bucket[span.label] = bucket.get(span.label, 0) + 1
        out[name] = buckets
    return out

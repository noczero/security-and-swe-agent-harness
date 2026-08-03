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
from pii.synth import GEN_SCAFFOLDS, TEST_SCAFFOLDS, TRAIN_SCAFFOLDS, Pools, Synthesiser

# Share of every evaluation set that contains numbers but no PII. Fixed, and not
# a per-configuration knob, so precision stays comparable across experiments.
DISTRACTOR_RATIO = 0.15


@dataclass
class Split:
    name: str
    examples: list
    optimistic: bool = False
    note: str = ""
    # Only REAL carries one: the record of which corpus rows were held out, kept
    # as data rather than prose so the exclusion can be checked on disk.
    manifest: dict | None = None

    def __len__(self) -> int:
        return len(self.examples)


def build(
    n_train: int = 6000,
    n_dev: int = 400,
    n_gen: int = 600,
    n_switched: int = 400,
    seed: int = 0,
    corpus_rows: list | None = None,
    train_scaffolds=TRAIN_SCAFFOLDS,
    n_test: int = 800,
    train_distractors: int = 0,
    widen_train_names: bool = False,
    corpus_repeat: int = 1,
    train_text_distractors: int = 0,
) -> dict[str, Split]:
    """Build train and the evaluation splits.

    Train and DEV share pools and scaffolds; GEN and TEST share neither with
    training, nor with each other. That structure is what the protocol rests on.

    `train_scaffolds` selects which sentence frames training may use, so a
    narrower configuration can be run as a control against identical held-out
    frames.
    """
    train_pools, gen_pools, test_pools = Pools.split(seed=seed, widen_train=widen_train_names)

    train_synth = Synthesiser(train_pools, seed=seed, scaffold_indices=train_scaffolds)
    dev_synth = Synthesiser(train_pools, seed=seed + 1, scaffold_indices=train_scaffolds)
    gen_synth = Synthesiser(gen_pools, seed=seed + 2, scaffold_indices=GEN_SCAFFOLDS)
    switched_synth = Synthesiser(gen_pools, seed=seed + 3, scaffold_indices=GEN_SCAFFOLDS)
    test_synth = Synthesiser(test_pools, seed=seed + 4, scaffold_indices=TEST_SCAFFOLDS)

    def with_distractors(synth, n: int) -> list:
        """Positives plus a fixed share of sentences containing no PII.

        Every evaluation set gets these, unconditionally and in the same
        proportion, whatever the training configuration. Without them precision
        cannot be measured: a set in which every sentence contains an entity
        never penalises a model for firing on a number it should have ignored.
        """
        return synth.generate(n) + synth.distractors(round(n * DISTRACTOR_RATIO))

    splits = {
        "train": Split(
            "train",
            train_synth.generate(n_train)
            + train_synth.distractors(train_distractors)
            + train_synth.text_distractors(train_text_distractors),
        ),
        "dev": Split(
            "dev",
            with_distractors(dev_synth, n_dev),
            optimistic=True,
            note="Same pools and scaffolds as training. Measures memorisation as much as skill.",
        ),
        "gen": Split(
            "gen",
            with_distractors(gen_synth, n_gen),
            note="Held-out entity pools and held-out scaffolds. Used to choose between "
                 "configurations, so it is a development set — not an untouched one.",
        ),
        "switched": Split(
            "switched",
            [e for e in (switched_synth.code_switched() for _ in range(n_switched))],
            note="Built by us; no public EN-KO code-switched NER benchmark exists.",
        ),
        "test": Split(
            "test",
            with_distractors(test_synth, n_test),
            note="A third pool partition and a third scaffold group, disjoint from both training "
                 "and GEN. Scored once, at the end; nothing was tuned against it.",
        ),
    }

    if corpus_rows is not None:
        corpus_train, corpus_held, manifest = quarantine(corpus_rows, holdout=0.2, seed=seed)
        # Kept as its own split rather than merged into `train`, so leakage can be
        # attributed to a source. Overlap with our generator and overlap with real
        # corpus text mean entirely different things; pooling them hides that.
        # Repeating oversamples real text without touching REAL: the quarantine
        # split is unchanged, so the evaluation set stays byte-identical and the
        # comparison against earlier runs survives.
        splits["train_corpus"] = Split(
            "train_corpus",
            corpus_train * corpus_repeat,
            note="Public corpus rows used for training; the held-out remainder is REAL.",
        )
        splits["real"] = Split(
            "real",
            corpus_held,
            note=f"Public corpus rows quarantined from training; manifest records {manifest['n_held_out']} held-out indices.",
            manifest=manifest,
        )

    return splits


def training_examples(splits: dict[str, Split]) -> list:
    """Everything the model trains on: our generator plus the corpus rows."""
    corpus = splits["train_corpus"].examples if "train_corpus" in splits else []
    return splits["train"].examples + corpus


def leakage_report(splits: dict[str, Split]) -> dict:
    """Entity surfaces each evaluation split shares with training, by source.

    The two sources are kept apart because they mean opposite things.

    Overlap with **our generator** would break the pool partition and make a GEN
    score meaningless. It must be zero, and asserting it is the check that turns
    "held-out generators" from a promise into a fact — it has already caught one
    real leak.

    Overlap with the **public corpus rows** is a fact about names, not a defect.
    Korean given names are drawn from a small inventory, so a synthesised 한지은
    can coincide with a real one that happens to appear in KLUE-NER. Suppressing
    that would mean editing the evaluation set to remove exactly the most common
    names, which biases it. So it is measured and reported instead.
    """

    def surfaces(split: Split) -> set[str]:
        return {s.text_from(e.text) for e in split.examples for s in e.spans}

    synthetic = surfaces(splits["train"])
    corpus = surfaces(splits["train_corpus"]) if "train_corpus" in splits else set()

    report: dict = {}
    for name, split in splits.items():
        if name in ("train", "train_corpus"):
            continue
        report[name] = sorted(synthetic & surfaces(split))
        if corpus:
            report[f"{name}_vs_corpus"] = sorted(corpus & surfaces(split))
    return report


def support(splits: dict[str, Split]) -> dict[str, dict[str, dict[str, int]]]:
    """Per-split, per-bucket, per-type gold counts.

    Reported so a thin type is visible *before* anyone quotes a rate about it.
    """
    out: dict = {}
    for name, split in splits.items():
        buckets: dict = {}
        for example in split.examples:
            bucket = buckets.setdefault(example.bucket, {})
            for span in example.spans:
                bucket[span.label] = bucket.get(span.label, 0) + 1
        out[name] = buckets
    return out

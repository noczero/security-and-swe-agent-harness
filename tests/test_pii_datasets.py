"""The evaluation splits.

The single most important assertion in this file is that GEN shares no entity
surface and no scaffold with training. Without it, "held-out generators" is a
promise; with it, a GEN score cannot come from memorisation.
"""

import pytest

from pii.datasets import (
    HELDOUT_SCAFFOLDS,
    TRAIN_SCAFFOLDS,
    build,
    leakage_report,
    support,
    training_examples,
)
from pii.schema import Span, bio_to_spans, presplit, spans_to_bio
from pii.synth import SCAFFOLDS, Example, Pools, Synthesiser


@pytest.fixture(scope="module")
def splits():
    return build(n_train=1200, n_dev=200, n_gen=300, n_switched=200, seed=0)


class TestSeparation:
    def test_gen_shares_no_entity_surface_with_training(self, splits):
        """The claim the whole protocol rests on."""
        leaked = leakage_report(splits)["gen"]
        assert not leaked, f"GEN leaks {len(leaked)} entity surfaces from training, e.g. {leaked[:5]}"

    def test_gen_uses_scaffolds_training_never_saw(self):
        train_frames = {v[TRAIN_SCAFFOLDS % len(v)] for v in SCAFFOLDS.values()}
        gen_frames = {v[HELDOUT_SCAFFOLDS % len(v)] for v in SCAFFOLDS.values()}
        assert not (train_frames & gen_frames), "GEN must not reuse a training frame"

    def test_dev_is_expected_to_leak_and_is_labelled_optimistic(self, splits):
        """DEV shares pools and scaffolds by design — so it must be flagged."""
        assert splits["dev"].optimistic
        assert "memorisation" in splits["dev"].note.lower()

    def test_every_pool_is_split_disjointly(self):
        train, held = Pools.split(seed=0)
        for field in ("surnames", "given", "en_first", "en_last", "provinces", "roads", "org_bases", "en_orgs"):
            assert not (set(getattr(train, field)) & set(getattr(held, field)))


class TestCorpusSourceIsTrackedSeparately:
    """A collision with a real name is not a collision with our generator.

    Korean given names come from a small inventory, so a synthesised 한지은 can
    coincide with a real one in KLUE-NER. The first full run hit exactly this.
    Pooling the two sources would either abort the run over a non-problem or —
    worse — invite deleting the common names from GEN, biasing it.
    """

    @staticmethod
    def _with_corpus_row(surface: str):
        text = f"{surface} 님이 확인했습니다"
        row = Example(text=text, spans=[Span(0, len(surface), "PER")], bucket="ko")
        return build(n_train=400, n_dev=50, n_gen=100, n_switched=50, seed=0, corpus_rows=[row] * 10)

    def test_a_name_shared_with_the_corpus_is_reported_not_charged_to_the_generator(self):
        plain = build(n_train=400, n_dev=50, n_gen=100, n_switched=50, seed=0)
        surface = next(
            s.text_from(e.text) for e in plain["gen"].examples for s in e.spans if s.label == "PER"
        )
        report = leakage_report(self._with_corpus_row(surface))
        assert report["gen"] == [], "the generator partition claim must stay exact"
        assert surface in report["gen_vs_corpus"], "the coincidence must still be visible"

    def test_corpus_rows_are_trained_on_but_kept_out_of_the_generator_split(self):
        splits = self._with_corpus_row("홍길동")
        assert "train_corpus" in splits
        assert len(training_examples(splits)) == len(splits["train"]) + len(splits["train_corpus"])

    def test_training_examples_works_without_corpora(self):
        splits = build(n_train=50, n_dev=10, n_gen=10, n_switched=10, seed=0)
        assert training_examples(splits) == splits["train"].examples

    def test_real_carries_the_manifest_as_data(self):
        """Prose cannot be checked; the held-out indices have to be on disk."""
        splits = self._with_corpus_row("홍길동")
        assert splits["real"].manifest["n_total"] == 10
        assert len(splits["real"].manifest["held_out_indices"]) == len(splits["real"])


class TestIntegrity:
    def test_every_split_round_trips(self, splits):
        for name, split in splits.items():
            for example in split.examples[:150]:
                units = presplit(example.text)
                assert bio_to_spans(units, spans_to_bio(units, example.spans)) == example.spans, name

    def test_every_gold_span_slices_to_its_entity(self, splits):
        for name, split in splits.items():
            for example in split.examples[:150]:
                for span in example.spans:
                    assert example.text[span.start : span.end].strip(), name

    def test_switched_examples_contain_both_languages(self, splits):
        for example in splits["switched"].examples[:60]:
            assert any("가" <= c <= "힣" for c in example.text), "no Korean"
            assert any("a" <= c.lower() <= "z" for c in example.text), "no Latin"
            assert example.bucket == "code_switched"

    def test_switched_has_two_entities_per_sentence(self, splits):
        assert all(len(e.spans) == 2 for e in splits["switched"].examples[:60])


class TestSupportReporting:
    def test_support_counts_exist_per_split_and_type(self, splits):
        table = support(splits)
        assert "gen" in table and "dev" in table
        gen_types = {t for bucket in table["gen"].values() for t in bucket}
        assert gen_types, "GEN reports no entity types"

    def test_thin_types_are_visible_rather_than_hidden(self, splits):
        """Support must be inspectable before anyone quotes a rate about it."""
        table = support(splits)
        for bucket in table["gen"].values():
            for count in bucket.values():
                assert isinstance(count, int)


class TestDeterminism:
    def test_builds_are_reproducible(self):
        a = build(n_train=100, n_dev=50, n_gen=50, n_switched=50, seed=7)
        b = build(n_train=100, n_dev=50, n_gen=50, n_switched=50, seed=7)
        for name in ("train", "dev", "gen", "switched"):
            assert [e.text for e in a[name].examples] == [e.text for e in b[name].examples]

    def test_different_seeds_give_different_data(self):
        a = build(n_train=100, n_dev=50, n_gen=50, n_switched=50, seed=1)
        b = build(n_train=100, n_dev=50, n_gen=50, n_switched=50, seed=2)
        assert [e.text for e in a["gen"].examples] != [e.text for e in b["gen"].examples]

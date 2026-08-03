"""The synthesiser.

The load-bearing test is the round-trip over a large sample: if a generated
example cannot survive pre-split -> tag -> decode, it is mislabelled training
data, and no model quality recovers from that. Catching it here makes it a
generation-time failure rather than a mysterious deficiency later.
"""

import pytest

from pii.encoding import decode, encode
from pii.schema import bio_to_spans, normalise, presplit, spans_to_bio
from pii.synth import (
    AGNOSTIC_KO_ID,
    DISTRACTORS_EN,
    DISTRACTORS_KO,
    EXTRA_TRAIN_GIVEN,
    EXTRA_TRAIN_SURNAMES,
    GEN_SCAFFOLDS,
    SCAFFOLDS,
    SHIPPED_SCAFFOLDS,
    TEXT_DISTRACTORS_EN,
    TEXT_DISTRACTORS_KO,
    TEST_SCAFFOLDS,
    TRAIN_SCAFFOLDS,
    Pools,
    Synthesiser,
    has_batchim,
    luhn_complete,
    particle,
    rrn,
)


@pytest.fixture(scope="module")
def train_pools():
    return Pools.split(seed=0)[0]


@pytest.fixture(scope="module")
def sample(train_pools):
    return Synthesiser(train_pools, seed=1).generate(600)


def roundtrip(text, spans):
    units = presplit(text)
    return bio_to_spans(units, spans_to_bio(units, spans))


class TestRoundTripInvariant:
    def test_every_gold_span_slices_to_its_entity(self, sample):
        for example in sample:
            for span in example.spans:
                assert span.text_from(example.text), "empty span"
                assert example.text[span.start : span.end] == span.text_from(example.text)

    def test_every_example_survives_the_round_trip(self, sample):
        """The invariant that makes the training data trustworthy."""
        failures = [e for e in sample if roundtrip(e.text, e.spans) != e.spans]
        assert not failures, (
            f"{len(failures)}/{len(sample)} examples mislabelled, e.g. "
            f"{failures[0].text!r} -> {[(s.start, s.end, s.label) for s in failures[0].spans]}"
        )

    def test_spans_never_include_a_trailing_particle(self, sample):
        """A span ending in a particle is the exact failure that scores zero."""
        for example in sample:
            for span in example.spans:
                surface = span.text_from(example.text)
                if span.label in ("PER", "ORG"):
                    assert not surface.endswith(("님", "씨", "군", "양")), surface

    def test_text_is_nfc(self, sample):
        for example in sample:
            assert example.text == normalise(example.text)


class TestBatchimAwareParticles:
    @pytest.mark.parametrize("syllable,expected", [("김", True), ("수", False), ("은", True), ("아", False)])
    def test_batchim_detection(self, syllable, expected):
        assert has_batchim(syllable) is expected

    def test_particle_allomorph_follows_batchim(self):
        assert particle("김철수", "topic") == "는"   # 수 has no final consonant
        assert particle("박지은", "topic") == "은"   # 은 does
        assert particle("김철수", "subject") == "가"
        assert particle("박지은", "subject") == "이"

    def test_non_hangul_takes_the_open_form(self):
        assert particle("John", "topic") == "는"


class TestRRN:
    def test_pre_2020_numbers_satisfy_the_check_digit(self):
        import random

        rng = random.Random(0)
        for _ in range(200):
            value = rrn(rng, post_2020=False).replace("-", "")
            weights = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
            expected = (11 - sum(int(d) * w for d, w in zip(value, weights)) % 11) % 10
            assert int(value[-1]) == expected

    def test_post_2020_numbers_mostly_do_not(self):
        """The reform randomised the trailing digits; only ~10% pass by chance.

        A generator emitting only valid numbers would teach a distribution that
        does not exist and invite a checksum-gated detector.
        """
        import random

        rng = random.Random(0)
        values = [rrn(rng, post_2020=True).replace("-", "") for _ in range(2000)]
        weights = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
        valid = sum(
            int(v[-1]) == (11 - sum(int(d) * w for d, w in zip(v, weights)) % 11) % 10 for v in values
        )
        assert 0.03 < valid / len(values) < 0.20, f"expected ~10% incidental validity, got {valid / len(values):.3f}"

    def test_both_populations_appear(self):
        import random

        rng = random.Random(7)
        values = [rrn(rng) for _ in range(400)]
        weights = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
        valid = sum(
            int(v.replace("-", "")[-1])
            == (11 - sum(int(d) * w for d, w in zip(v.replace("-", ""), weights)) % 11) % 10
            for v in values
        )
        assert 0.3 < valid / len(values) < 0.8, "the mix must contain both populations"

    def test_shape_is_thirteen_digits(self):
        import random

        rng = random.Random(0)
        for _ in range(50):
            assert len(rrn(rng).replace("-", "")) == 13


class TestCards:
    def test_generated_cards_pass_luhn(self):
        import random

        rng = random.Random(0)
        for prefix in ("4", "51", "37", "9430"):
            number = luhn_complete(prefix, rng)
            total = 0
            for index, digit in enumerate(reversed(number)):
                value = int(digit)
                if index % 2 == 1:
                    value *= 2
                    if value > 9:
                        value -= 9
                total += value
            assert total % 10 == 0, f"{number} fails Luhn"


class TestPhones:
    def test_mobile_numbers_respect_the_numbering_rule(self, train_pools):
        """010-ABYY-YYYY with A in 2-9; the brief's own example violates this."""
        synth = Synthesiser(train_pools, seed=3)
        mobiles = [
            s.text_from(e.text)
            for e in (synth.korean_phone() for _ in range(200))
            for s in e.spans
        ]
        for number in mobiles:
            digits = number.replace("-", "").replace("+82", "0")
            if digits.startswith("010"):
                assert digits[3] in "23456789", f"{number} violates 010-ABYY-YYYY"


class TestPoolPartition:
    def test_pools_are_disjoint_so_gen_is_meaningful(self):
        train, gen, test = Pools.split(seed=0)
        for field in ("surnames", "given", "en_first", "en_last", "provinces", "roads", "org_bases", "en_orgs"):
            overlap = (set(getattr(train, field)) & set(getattr(gen, field))) | (
                set(getattr(train, field)) & set(getattr(test, field))
            )
            assert not overlap, f"{field} leaks out of training: {overlap}"

    def test_partition_is_deterministic(self):
        assert Pools.split(seed=0)[0].surnames == Pools.split(seed=0)[0].surnames


class TestWideningTrainingNamesOnly:
    """Extra Korean names go into training and nowhere else.

    Widening the base lists instead would change GEN and TEST, and every earlier
    experiment would stop being comparable. Holding the evaluation fixed while
    varying the training data is the only way the comparison stays controlled.
    """

    def test_the_held_out_pools_are_untouched(self):
        narrow, wide = Pools.split(seed=0), Pools.split(seed=0, widen_train=True)
        assert narrow[1] == wide[1], "GEN pools must not move"
        assert narrow[2] == wide[2], "TEST pools must not move"

    def test_training_actually_gets_wider(self):
        narrow, wide = Pools.split(seed=0)[0], Pools.split(seed=0, widen_train=True)[0]
        assert len(wide.given) > len(narrow.given) * 3
        assert len(wide.surnames) > len(narrow.surnames) * 3

    def test_the_extras_never_collide_with_a_held_out_name(self):
        """A collision would put a GEN syllable into training and leak the set."""
        _, gen, test = Pools.split(seed=0, widen_train=True)
        assert not (set(EXTRA_TRAIN_SURNAMES) & (set(gen.surnames) | set(test.surnames)))
        assert not (set(EXTRA_TRAIN_GIVEN) & (set(gen.given) | set(test.given)))

    def test_extras_are_disjoint_from_the_base_lists(self):
        from pii.synth import GIVEN_SYLLABLES, SURNAMES

        assert not (set(EXTRA_TRAIN_SURNAMES) & set(SURNAMES))
        assert not (set(EXTRA_TRAIN_GIVEN) & set(GIVEN_SYLLABLES))

    def test_extras_contain_no_duplicates(self):
        assert len(set(EXTRA_TRAIN_SURNAMES)) == len(EXTRA_TRAIN_SURNAMES)
        assert len(set(EXTRA_TRAIN_GIVEN)) == len(EXTRA_TRAIN_GIVEN)

    def test_extras_are_hangul_only(self):
        """A CJK character slipped into the pool once already."""
        for syllable in EXTRA_TRAIN_SURNAMES + EXTRA_TRAIN_GIVEN:
            assert len(syllable) == 1 and "가" <= syllable <= "힣", f"{syllable!r} is not Hangul"


class TestTypeAgnosticFrames:
    """The fix for the measured cue-word dependence.

    The first model scored 1.000 on RRN inside training frames and 0.244 outside
    them, labelling 40 of 61 held-out RRNs as PHONE. It had learned the cue word.
    These frames remove the cue entirely, and they only do their job if RRN,
    PHONE and CARD share the *same* frame at the *same* index — otherwise the
    frame itself becomes the new cue.
    """

    @pytest.mark.parametrize("index", list(AGNOSTIC_KO_ID and range(len(SCAFFOLDS["ko_rrn"]))))
    def test_identifier_types_agree_on_which_frames_are_agnostic(self, index):
        frames = {SCAFFOLDS[k][index] for k in ("ko_rrn", "ko_phone", "ko_card")}
        if SCAFFOLDS["ko_rrn"][index] in AGNOSTIC_KO_ID:
            assert len(frames) == 1, "an agnostic frame must be identical across identifier types"
        else:
            assert len(frames) == 3, "a cued frame must differ per type"

    def test_no_agnostic_frame_names_an_entity_type(self):
        for frame in AGNOSTIC_KO_ID:
            for cue in ("주민등록번호", "주민번호", "전화", "연락처", "휴대폰", "카드"):
                assert cue not in frame, f"{frame!r} still carries the cue {cue!r}"

    def test_every_held_out_group_mixes_cued_and_agnostic_frames(self):
        """So neither configuration is graded on a distribution skewed to it."""
        for group in (GEN_SCAFFOLDS, TEST_SCAFFOLDS):
            selected = [SCAFFOLDS["ko_rrn"][i] for i in group]
            assert any(f in AGNOSTIC_KO_ID for f in selected), f"{group} has no agnostic frame"
            assert any(f not in AGNOSTIC_KO_ID for f in selected), f"{group} has no cued frame"

    def test_widening_actually_adds_agnostic_frames_to_training(self):
        shipped = [SCAFFOLDS["ko_rrn"][i] for i in SHIPPED_SCAFFOLDS]
        widened = [SCAFFOLDS["ko_rrn"][i] for i in TRAIN_SCAFFOLDS]
        assert not any(f in AGNOSTIC_KO_ID for f in shipped), "the control must see no agnostic frame"
        assert any(f in AGNOSTIC_KO_ID for f in widened), "the variant must see some"


class TestDistractors:
    """Sentences with numbers and no PII.

    Every sentence the generator made used to contain an entity, so the model had
    never seen a number it should ignore — visible as Korean PHONE recall 1.000
    against precision 0.399. These must stay genuinely negative, and must stay
    confusable, or they teach nothing.
    """

    def test_distractors_carry_no_spans(self, train_pools):
        synth = Synthesiser(train_pools, seed=2)
        assert all(e.spans == [] for e in synth.distractors(80))

    def test_distractors_are_confusable_with_the_real_types(self, train_pools):
        """A negative that looks nothing like a positive is free to get right."""
        import re

        texts = [e.text for e in Synthesiser(train_pools, seed=4).distractors(300)]
        assert any(re.search(r"\d{8}-\d{4}", t) for t in texts), "none resembles a hyphenated identifier"

    def test_no_distractor_is_card_shaped(self, train_pools):
        """A 16-digit Luhn-valid negative would teach the model to miss real cards."""
        import re

        for text in (e.text for e in Synthesiser(train_pools, seed=5).distractors(400)):
            digits = re.sub(r"\D", "", text)
            assert len(digits) < 16, f"{text!r} carries a card-length digit run"

    def test_no_distractor_contains_an_actual_entity(self, train_pools):
        """Guards against a 'negative' that quietly holds a phone number."""
        import re

        for text in (e.text for e in Synthesiser(train_pools, seed=6).distractors(400)):
            assert not re.search(r"01[016-9]-?\d{3,4}-?\d{4}", text), f"{text!r} contains a mobile number"
            assert "@" not in text, f"{text!r} contains an email"

    def test_numbers_vary_rather_than_repeating_a_dozen_fixed_strings(self, train_pools):
        """Fixed literals would be memorised as strings instead of taught as a shape."""
        texts = {e.text for e in Synthesiser(train_pools, seed=7).distractors(300)}
        assert len(texts) > 150, f"only {len(texts)} distinct negatives in 300 draws"

    def test_distractors_are_partitioned_like_the_scaffolds(self):
        """Compared on *frames*, not rendered text.

        Once the numbers are randomised two rendered sentences essentially never
        collide, so comparing text would pass even if both halves drew from the
        same frame. This test was briefly written that way and proved nothing.
        """
        for group_a, group_b in ((TRAIN_SCAFFOLDS, GEN_SCAFFOLDS),
                                 (TRAIN_SCAFFOLDS, TEST_SCAFFOLDS),
                                 (GEN_SCAFFOLDS, TEST_SCAFFOLDS)):
            for pool in (DISTRACTORS_KO, DISTRACTORS_EN):
                a = {pool[i][0] for i in group_a if i < len(pool)}
                b = {pool[i][0] for i in group_b if i < len(pool)}
                assert not (a & b), f"distractor frames shared between {group_a} and {group_b}: {a & b}"


class TestTextDistractors:
    """Prose with no PII and no numbers, added to training only.

    The numeric negatives taught that a digit run is not automatically an
    identifier; they taught nothing about words. The model labelled 교육 as an ORG
    in 34 held-out sentences — an unfamiliar noun sitting where entities usually
    sit. These are the fix.
    """

    def test_they_carry_no_spans(self, train_pools):
        assert all(e.spans == [] for e in Synthesiser(train_pools, seed=2).text_distractors(60))

    def test_they_contain_no_digits(self, train_pools):
        """Otherwise they duplicate the numeric negatives instead of adding to them."""
        for example in Synthesiser(train_pools, seed=3).text_distractors(80):
            assert not any(c.isdigit() for c in example.text), example.text

    def test_their_vocabulary_avoids_what_is_distinctive_to_the_held_out_sets(self):
        """Training on the dev set's own distinctive words would be memorisation.

        Compared against tokens that appear in a held-out scaffold and in **no**
        training scaffold. A word training already contains cannot leak by also
        appearing here — the earlier version of this test compared against all
        held-out tokens and flagged ordinary verb endings, which proved nothing.
        """
        def tokens(indices):
            return {w for key in SCAFFOLDS for i in indices if i < len(SCAFFOLDS[key])
                    for w in SCAFFOLDS[key][i].split()}

        distinctive = tokens(GEN_SCAFFOLDS + TEST_SCAFFOLDS) - tokens(TRAIN_SCAFFOLDS)
        assert distinctive, "nothing distinguishes the held-out scaffolds — the test is vacuous"
        for text in TEXT_DISTRACTORS_KO + TEXT_DISTRACTORS_EN:
            leaked = [w for w in text.split() if w in distinctive]
            assert not leaked, f"{text!r} borrows {leaked} from a held-out scaffold"

    def test_they_never_reach_an_evaluation_set(self):
        """Adding them to GEN would change it and void every earlier comparison."""
        from pii.datasets import build

        plain = build(n_train=100, n_dev=40, n_gen=60, n_switched=40, seed=0)
        with_text = build(n_train=100, n_dev=40, n_gen=60, n_switched=40, seed=0,
                          train_text_distractors=40)
        for split in ("dev", "gen", "switched", "test"):
            assert [e.text for e in plain[split].examples] == [e.text for e in with_text[split].examples]
        assert len(with_text["train"]) > len(plain["train"])


class TestCoverageAndDeterminism:
    def test_all_seven_types_are_generated(self, sample):
        produced = {s.label for e in sample for s in e.spans}
        assert produced == {"PER", "RRN", "PHONE", "EMAIL", "ADDRESS", "CARD", "ORG"}

    def test_all_three_buckets_are_generated(self, sample):
        assert {e.bucket for e in sample} == {"en", "ko", "code_switched"}

    def test_hard_negatives_are_present(self, sample):
        """Entities whose final syllable is also a particle."""
        surfaces = [s.text_from(e.text) for e in sample for s in e.spans]
        assert any(s.endswith("은") for s in surfaces), "no particle-shaped name ending"
        assert any(s.endswith("도") or "도 " in s for s in surfaces), "no province-suffix address"

    def test_generation_is_deterministic(self, train_pools):
        a = Synthesiser(train_pools, seed=5).generate(30)
        b = Synthesiser(train_pools, seed=5).generate(30)
        assert [e.text for e in a] == [e.text for e in b]


class TestEncodesForTheModel:
    def test_generated_examples_encode_and_decode_through_the_tokenizer(self, sample):
        pytest.importorskip("transformers")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base")
        for example in sample[:40]:
            enc = encode(example.text, example.spans, tok)
            words = [example.text[s:e] for s, e in presplit(example.text)]
            word_ids = tok(words, is_split_into_words=True, truncation=True, max_length=256).word_ids()
            preds = [l if l != -100 else 0 for l in enc["labels"]]
            assert decode(example.text, word_ids, preds) == example.spans

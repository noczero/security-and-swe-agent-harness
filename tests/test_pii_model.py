"""The training and inference path.

The interesting failure here is not the model — it is the bookkeeping around it.
`predict` pads a batch of different-length sequences, then has to read each row's
labels back against *that row's* word ids. Get it wrong and predictions bleed
across rows in a way no loss curve reveals.

So the load-bearing test asks one question: does batching change the answer? It
runs against a deliberately tiny randomly-initialised encoder, because the
question is about our indexing, not about anything the weights know.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from pii.encoding import IGNORE_INDEX
from pii.model import collate, forward_determinism, load_tokenizer, predict
from pii.schema import LABELS

TEXTS = [
    "김철수는 어제 회의에 참석했습니다",
    "Please contact John Smith about the report",
    "담당 박지은이 john99@example.com 에게 전달했습니다",
    "주민등록번호 900101-1234567 확인 부탁드립니다",
    "짧다",
    "   ",
]


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer()


@pytest.fixture(scope="module")
def tiny_model(tokenizer):
    """A 2-layer encoder with the real vocabulary and random weights.

    Real weights would answer a different question and cost a download.
    """
    from transformers import AutoConfig, AutoModelForTokenClassification

    config = AutoConfig.from_pretrained(
        "FacebookAI/xlm-roberta-base",
        num_labels=len(LABELS),
        num_hidden_layers=2,
        hidden_size=32,
        num_attention_heads=2,
        intermediate_size=64,
    )
    torch.manual_seed(0)
    return AutoModelForTokenClassification.from_config(config).eval()


class TestCollate:
    def test_rows_are_padded_to_the_widest_with_the_right_fillers(self):
        batch = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [0, 1, 2]},
            {"input_ids": [4], "attention_mask": [1], "labels": [3]},
        ]
        out = collate(batch, pad_id=7)
        assert out["input_ids"].tolist() == [[1, 2, 3], [4, 7, 7]]
        assert out["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
        assert out["labels"].tolist() == [[0, 1, 2], [3, IGNORE_INDEX, IGNORE_INDEX]]

    def test_padding_labels_are_ignored_by_the_loss(self):
        """-100 is not a label id; a real one there would train on padding."""
        out = collate(
            [{"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [0, 0]},
             {"input_ids": [1], "attention_mask": [1], "labels": [0]}],
            pad_id=0,
        )
        assert IGNORE_INDEX not in range(len(LABELS))
        assert out["labels"][1][-1].item() == IGNORE_INDEX


class TestBatchingBookkeeping:
    def test_batching_does_not_change_predictions(self, tiny_model, tokenizer):
        """The test this file exists for: padding must not leak between rows."""
        one_at_a_time = predict(TEXTS, tiny_model, tokenizer, batch_size=1)
        in_one_batch = predict(TEXTS, tiny_model, tokenizer, batch_size=len(TEXTS))
        assert one_at_a_time == in_one_batch

    def test_a_prediction_is_returned_for_every_input(self, tiny_model, tokenizer):
        assert len(predict(TEXTS, tiny_model, tokenizer, batch_size=4)) == len(TEXTS)

    def test_every_returned_span_lies_inside_its_own_text(self, tiny_model, tokenizer):
        for text, spans in zip(TEXTS, predict(TEXTS, tiny_model, tokenizer, batch_size=3)):
            for span in spans:
                assert 0 <= span.start < span.end <= len(text)

    def test_whitespace_and_empty_text_do_not_crash(self, tiny_model, tokenizer):
        assert predict(["", "   ", "\n"], tiny_model, tokenizer) == [[], [], []]


class TestDeterminismProbe:
    def test_cpu_forward_passes_are_bitwise_identical(self, tiny_model, tokenizer):
        """The probe must report True where determinism genuinely holds.

        Otherwise a False on MPS proves nothing — it could just be a broken probe.
        """
        result = forward_determinism(tiny_model, tokenizer, TEXTS[:3], device="cpu")
        assert result["bitwise_identical"]
        assert result["max_logit_delta"] == 0.0
        assert result["predicted_labels_identical"]

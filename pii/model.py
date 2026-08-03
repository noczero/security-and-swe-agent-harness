"""Training and inference for the span tagger.

Separate from the scripts so the training loop, the prediction path and the
determinism probes are the *same* code the CLI, the baseline and the tests run.
Track 3 taught this the expensive way: two components were verified in one
environment and shipped inert in another, because the thing that ran was not the
thing that was checked.

Two decisions are load-bearing and both come from the encoder research:

- **Inference happens on CPU**, which is also where evaluation runs. The brief
  calls GPU-free operation advantageous, so the numbers should come from the
  configuration we claim to ship, not from a faster one.
- **Predictions are decoded from unit offsets**, never from
  `return_offsets_mapping`. XLM-R emits a lone `▁` token whose offset points at
  the following character; trusting it scored a correct model 0/6.
"""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass

import torch
from torch.utils.data import DataLoader

from pii.encoding import IGNORE_INDEX, decode, encode
from pii.schema import LABELS, Span, normalise, presplit

BASE_MODEL = "FacebookAI/xlm-roberta-base"

# The pre-split roughly doubles sequence length on Korean (10.1 -> 16.8 tokens
# per sentence, measured), so 256 is generous for the sentence-length inputs the
# brief describes, and truncation is recorded when it bites.
MAX_LENGTH = 256


def pick_device(prefer: str = "auto") -> str:
    if prefer != "auto":
        return prefer
    return "mps" if torch.backends.mps.is_available() else "cpu"


def pin_seeds(seed: int) -> None:
    """Seed every generator the training loop draws from."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def collate(batch: list[dict], pad_id: int) -> dict:
    width = max(len(b["input_ids"]) for b in batch)

    def pad(key: str, filler: int):
        return torch.tensor([b[key] + [filler] * (width - len(b[key])) for b in batch])

    return {
        "input_ids": pad("input_ids", pad_id),
        "attention_mask": pad("attention_mask", 0),
        "labels": pad("labels", IGNORE_INDEX),
    }


def build_model(tokenizer=None, base: str = BASE_MODEL, device: str = "cpu"):
    """A fresh token-classification head over the pinned encoder."""
    from transformers import AutoModelForTokenClassification

    model = AutoModelForTokenClassification.from_pretrained(
        base,
        num_labels=len(LABELS),
        id2label={i: label for i, label in enumerate(LABELS)},
        label2id={label: i for i, label in enumerate(LABELS)},
    )
    return model.to(device)


def load_tokenizer(base: str = BASE_MODEL):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(base)


@dataclass
class TrainStats:
    n_examples: int
    epochs: int
    batch_size: int
    learning_rate: float
    seed: int
    steps: int
    seconds: float
    final_loss: float
    device: str
    peak_mps_gb: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def train(
    model,
    tokenizer,
    examples,
    *,
    device: str = "cpu",
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 3e-5,
    seed: int = 0,
    log=lambda *_: None,
) -> TrainStats:
    """Fine-tune in place. Returns the numbers the report has to quote."""
    pin_seeds(seed)
    encoded = [encode(e.text, e.spans, tokenizer, max_length=MAX_LENGTH) for e in examples]
    loader = DataLoader(
        encoded,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=lambda b: collate(b, tokenizer.pad_token_id),
    )

    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.train()
    start = time.time()
    steps = 0
    loss_value = float("nan")
    peak_mps = 0

    for epoch in range(epochs):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            optimiser.step()
            optimiser.zero_grad()
            steps += 1
            loss_value = loss.item()
            if device == "mps":
                peak_mps = max(peak_mps, torch.mps.driver_allocated_memory())
            if steps % 100 == 0:
                log(f"  epoch {epoch + 1}/{epochs} step {steps} loss {loss_value:.4f}")

    return TrainStats(
        n_examples=len(examples),
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        steps=steps,
        seconds=time.time() - start,
        final_loss=loss_value,
        device=device,
        peak_mps_gb=round(peak_mps / 1e9, 2) if device == "mps" else None,
    )


def _encode_for_inference(text: str, tokenizer):
    words = [text[s:e] for s, e in presplit(text)]
    encoding = tokenizer(
        words or [""],
        is_split_into_words=True,
        truncation=True,
        max_length=MAX_LENGTH,
    )
    return encoding


@torch.no_grad()
def predict(texts: list[str], model, tokenizer, *, device: str = "cpu", batch_size: int = 32) -> list[list[Span]]:
    """Character spans for each text, decoded from unit offsets."""
    model.eval()
    spans: list[list[Span]] = []
    for offset in range(0, len(texts), batch_size):
        chunk = [normalise(t) for t in texts[offset : offset + batch_size]]
        encodings = [_encode_for_inference(t, tokenizer) for t in chunk]
        width = max(len(e["input_ids"]) for e in encodings)
        inputs = torch.tensor(
            [e["input_ids"] + [tokenizer.pad_token_id] * (width - len(e["input_ids"])) for e in encodings],
            device=device,
        )
        mask = torch.tensor(
            [e["attention_mask"] + [0] * (width - len(e["attention_mask"])) for e in encodings],
            device=device,
        )
        predictions = model(input_ids=inputs, attention_mask=mask).logits.argmax(-1).cpu().tolist()
        for text, encoding, row in zip(chunk, encodings, predictions):
            spans.append(decode(text, encoding.word_ids(), row[: len(encoding["input_ids"])]))
    return spans


def save(model, tokenizer, path) -> None:
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def load_trained(path, device: str = "cpu"):
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForTokenClassification.from_pretrained(path).to(device).eval()
    return model, tokenizer


# --- determinism -----------------------------------------------------------
#
# Reported rather than assumed. MPS is a different backend with different kernel
# selection, and "we pinned the seeds" is a claim about our code, not about the
# hardware underneath it.


@torch.no_grad()
def forward_determinism(model, tokenizer, texts: list[str], *, device: str, repeats: int = 5) -> dict:
    """Repeat one forward pass and report how far the logits move."""
    model.eval()
    chunk = [normalise(t) for t in texts]
    encodings = [_encode_for_inference(t, tokenizer) for t in chunk]
    width = max(len(e["input_ids"]) for e in encodings)
    inputs = torch.tensor(
        [e["input_ids"] + [tokenizer.pad_token_id] * (width - len(e["input_ids"])) for e in encodings],
        device=device,
    )
    mask = torch.tensor(
        [e["attention_mask"] + [0] * (width - len(e["attention_mask"])) for e in encodings],
        device=device,
    )

    reference = model(input_ids=inputs, attention_mask=mask).logits.cpu()
    worst = 0.0
    labels_agree = True
    for _ in range(repeats - 1):
        again = model(input_ids=inputs, attention_mask=mask).logits.cpu()
        worst = max(worst, (again - reference).abs().max().item())
        labels_agree &= bool((again.argmax(-1) == reference.argmax(-1)).all())

    return {
        "device": device,
        "repeats": repeats,
        "max_logit_delta": worst,
        "predicted_labels_identical": labels_agree,
        "bitwise_identical": worst == 0.0,
    }


def training_determinism(examples, tokenizer, *, device: str, seed: int = 0, steps: int = 12) -> dict:
    """Train twice from the same seed and compare the resulting weights.

    Cheap on purpose — a dozen steps is enough to answer whether the backend
    reproduces, and repeating a full run to find out would cost more than the
    answer is worth.
    """
    losses = []
    snapshots = []
    for _ in range(2):
        # Seed *before* building: the classification head is randomly initialised,
        # so seeding afterwards compares two different starting points and reports
        # the difference as backend nondeterminism. That mistake was made here once.
        pin_seeds(seed)
        model = build_model(device=device)
        encoded = [encode(e.text, e.spans, tokenizer, max_length=MAX_LENGTH) for e in examples]
        loader = DataLoader(
            encoded,
            batch_size=8,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
            collate_fn=lambda b: collate(b, tokenizer.pad_token_id),
        )
        optimiser = torch.optim.AdamW(model.parameters(), lr=3e-5)
        model.train()
        taken = 0
        for batch in loader:
            if taken >= steps:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            optimiser.step()
            optimiser.zero_grad()
            taken += 1
        losses.append(loss.item())
        snapshots.append([p.detach().float().cpu().clone() for p in model.parameters()])

    delta = max((a - b).abs().max().item() for a, b in zip(*snapshots))
    return {
        "device": device,
        "steps": steps,
        "seed": seed,
        "final_losses": losses,
        "max_parameter_delta": delta,
        "weights_identical": delta == 0.0,
    }

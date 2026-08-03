"""End-to-end pipeline proof: synthesise -> train on MPS -> infer on CPU.

Deliberately tiny. The point is not a good model but a real number and a working
path, measured on this machine before any of it is scaled up. The Track 3
equivalent of this script surfaced a broken toolchain, a wrong environment
assumption and a dead component before any of them could waste a scored run.
"""

from __future__ import annotations

import random
import time

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer

from pii.encoding import IGNORE_INDEX, decode, encode
from pii.schema import LABELS, Span, normalise, presplit

MODEL = "FacebookAI/xlm-roberta-base"
SURNAMES = ["김", "이", "박", "최", "정", "강", "조", "윤", "장", "임"]
GIVEN = ["철수", "영희", "지은", "민수", "하은", "서준", "도윤", "수아"]
EN_NAMES = ["John Smith", "Mary Jones", "David Lee", "Anna Park"]
PARTICLES = ["는", "은", "이", "가", "님", "씨", "에게", "께"]


def rrn(rng: random.Random) -> str:
    """A synthetic RRN, both pre- and post-2020 populations.

    Pre-2020 numbers satisfy the check digit: weights 2..9,2..5 over digits
    1-12, mod 11, then (11-r) mod 10. Post-2020 numbers do not - the reform
    randomised every digit after the sex digit, so only ~10% pass by accident.
    Emitting both matters: a checksum-gated detector would miss most real ones.
    """
    body = f"{rng.randint(0, 99):02d}{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}"
    body += str(rng.choice([1, 2, 3, 4]))
    body += f"{rng.randint(0, 99999):05d}"
    if rng.random() < 0.5:  # post-2020: trailing digit arbitrary
        return f"{body[:6]}-{body[6:]}{rng.randint(0, 9)}"
    weights = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
    check = (11 - sum(int(d) * w for d, w in zip(body, weights)) % 11) % 10
    return f"{body[:6]}-{body[6:]}{check}"


def synth(n: int, seed: int = 0) -> list[tuple[str, list[Span]]]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        kind = rng.randrange(4)
        if kind == 0:
            name = rng.choice(SURNAMES) + rng.choice(GIVEN)
            text = f"{name}{rng.choice(PARTICLES)} 회사에 갔습니다"
            spans = [Span(0, len(name), "PER")]
        elif kind == 1:
            num = f"010-{rng.randint(2000, 9999)}-{rng.randint(1000, 9999)}"
            text = f"연락처는 {num}로 바뀌었습니다"
            spans = [Span(text.index(num), text.index(num) + len(num), "PHONE")]
        elif kind == 2:
            value = rrn(rng)
            text = f"주민등록번호 {value} 확인 바랍니다"
            spans = [Span(text.index(value), text.index(value) + len(value), "RRN")]
        else:  # code-switched
            name = rng.choice(EN_NAMES)
            text = f"담당자는 {name} 입니다"
            spans = [Span(text.index(name), text.index(name) + len(name), "PER")]
        out.append((normalise(text), spans))
    return out


def collate(batch, pad_id):
    width = max(len(b["input_ids"]) for b in batch)
    return {
        "input_ids": torch.tensor([b["input_ids"] + [pad_id] * (width - len(b["input_ids"])) for b in batch]),
        "attention_mask": torch.tensor([b["attention_mask"] + [0] * (width - len(b["attention_mask"])) for b in batch]),
        "labels": torch.tensor([b["labels"] + [IGNORE_INDEX] * (width - len(b["labels"])) for b in batch]),
    }


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}\n")

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForTokenClassification.from_pretrained(MODEL, num_labels=len(LABELS)).to(device)

    train = synth(300, seed=0)
    encoded = [encode(t, s, tok) for t, s in train]
    loader = DataLoader(encoded, batch_size=16, shuffle=True,
                        collate_fn=lambda b: collate(b, tok.pad_token_id))

    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-5)
    model.train()
    start = time.time()
    steps = 0
    for _ in range(3):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            optimiser.step()
            optimiser.zero_grad()
            steps += 1
    elapsed = time.time() - start
    print(f"trained {steps} steps on {len(train)} examples in {elapsed:.1f}s "
          f"({elapsed / steps * 1000:.0f} ms/step, final loss {loss.item():.3f})")
    if device == "mps":
        print(f"peak MPS driver alloc: {torch.mps.driver_allocated_memory() / 1e9:.2f} GB")
    print(f"extrapolated to 20k examples, 3 epochs: {elapsed / len(train) * 20000 / 60:.0f} min\n")

    # Inference on CPU only, since the brief calls GPU-free operation advantageous.
    model = model.to("cpu").eval()
    test = synth(60, seed=99)
    hits = gold_total = pred_total = 0
    latencies = []
    for text, gold in test:
        words = [text[s:e] for s, e in presplit(text)]
        enc = tok(words, is_split_into_words=True, truncation=True, max_length=256, return_tensors="pt")
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(**enc).logits[0]
        latencies.append((time.perf_counter() - t0) * 1000)
        preds = logits.argmax(-1).tolist()
        got = decode(text, tok(words, is_split_into_words=True, truncation=True, max_length=256).word_ids(), preds)
        hits += len(set((g.start, g.end, g.label) for g in got) & set((g.start, g.end, g.label) for g in gold))
        gold_total += len(gold)
        pred_total += len(got)

    precision = hits / pred_total if pred_total else 0.0
    recall = hits / gold_total if gold_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(f"CPU inference: {sum(latencies) / len(latencies):.0f} ms/sentence")
    print(f"exact-span micro P={precision:.3f} R={recall:.3f} F1={f1:.3f} "
          f"(hits {hits}/{gold_total} gold, {pred_total} predicted)")


if __name__ == "__main__":
    main()

# What the model outputs

Produced by `scripts/redact.py` against `models/pii-xlmr-v2`. Regenerate with the commands shown.

## The contract

For each input string the model returns three things:

1. **`text`** — the input, NFC-normalised. All offsets are defined against *this*, not against
   what you passed in. Normalisation can change character indices, so returning offsets against
   the original string would be wrong whenever the two differ.
2. **`spans`** — zero or more non-overlapping entities, each with `start`, `end`, `label` and the
   sliced `text`. `end` is exclusive, so `text[start:end]` is exactly the entity.
3. **`redacted`** — the same string with each span replaced by `[LABEL]`.

Labels are exactly the seven the brief names, and nothing else: `PER`, `RRN`, `PHONE`, `EMAIL`,
`ADDRESS`, `CARD`, `ORG`. There is no confidence score — the model emits an argmax label per
tagging unit, and a span is a maximal run of them.

## Human-readable output

```
$ uv run --frozen python scripts/redact.py --weights models/pii-xlmr-v2 --text "..."
```

```
10 sentence(s) on CPU, 7.3 ms/sentence
김철수는 010-2345-6789 로 연락 주세요
  -> [PER]는 [PHONE] 로 연락 주세요
     [  0:3  ] PER      김철수
     [  5:18 ] PHONE    010-2345-6789

주민등록번호 661115-4405968 확인 부탁드립니다
  -> 주민등록번호 [RRN] 확인 부탁드립니다
     [  7:21 ] RRN      661115-4405968

다음 정보를 확인해 주세요: 661115-4405968
  -> 다음 정보를 확인해 주세요: [RRN]
     [ 16:30 ] RRN      661115-4405968

주문번호 20260803-1147 로 접수되었습니다
  -> 주문번호 20260803-1147 로 접수되었습니다

회의는 2026년 8월 3일 14시입니다
  -> 회의는 2026년 8월 3일 14시입니다

Please contact John Smith at john99@example.com
  -> Please contact [PER] at [EMAIL]
     [ 15:25 ] PER      John Smith
     [ 29:47 ] EMAIL    john99@example.com

담당 박지은이 sarah12@example.org 에게 전달했습니다
  -> 담당 [PER]이 [EMAIL] 에게 전달했습니다
     [  3:6  ] PER      박지은
     [  8:27 ] EMAIL    sarah12@example.org

배송지는 서울특별시 강남구 세종대로 141 입니다
  -> 배송지는 [ADDRESS] 입니다
     [  5:23 ] ADDRESS  서울특별시 강남구 세종대로 141

결제 카드 5412-7512-3412-3456 승인되었습니다
  -> 결제 카드 [CARD] 승인되었습니다
     [  6:25 ] CARD     5412-7512-3412-3456

삼성물산 건설부문은 신규 계약을 체결했습니다
  -> [ORG]은 신규 계약을 체결했습니다
     [  0:9  ] ORG      삼성물산 건설부문

```

Four of these are worth reading closely.

**Particles survive redaction.** `김철수는` becomes `[PER]는` and `박지은이` becomes `[PER]이`.
The span stops at the name; the grammatical particle is not part of it and stays in the text.
This is the single hardest thing about Korean PII and the reason for the syllable pre-split.

**The same RRN is found with and without a cue word.** Sentences 2 and 3 carry the identical
number; the first announces it with 주민등록번호, the second says nothing at all. An earlier
version of this model got the second one wrong — it had learned the cue word rather than the
number's shape, and labelled 40 of 61 such cases `PHONE`.

**Numbers that are not PII are left alone.** `20260803-1147` is an order number shaped exactly
like an RRN, and the date is left intact. Before negatives were added to training, the model
flagged both.

**`삼성물산 건설부문` is a real organisation name** from KLUE-NER, included here because ORG on
real prose is the model's weakest type (F1 0.643). It happens to get this one right.

## Machine-readable output

```
$ uv run --frozen python scripts/redact.py --weights models/pii-xlmr-v2 --json \
      --text "담당 박지은이 sarah12@example.org 에게 전달했습니다" \
      --text "주문번호 20260803-1147 로 접수되었습니다"
{
  "device": "cpu",
  "ms_per_sentence": 18.97,
  "results": [
    {
      "text": "담당 박지은이 sarah12@example.org 에게 전달했습니다",
      "spans": [
        {
          "start": 3,
          "end": 6,
          "label": "PER",
          "text": "박지은"
        },
        {
          "start": 8,
          "end": 27,
          "label": "EMAIL",
          "text": "sarah12@example.org"
        }
      ],
      "redacted": "담당 [PER]이 [EMAIL] 에게 전달했습니다"
    },
    {
      "text": "주문번호 20260803-1147 로 접수되었습니다",
      "spans": [],
      "redacted": "주문번호 20260803-1147 로 접수되었습니다"
    }
  ]
}
```

A sentence with no PII returns an empty `spans` list and a `redacted` string identical to
`text` — not an error, and not a null.

## How a span is produced

The path from logits to the JSON above, because "the model outputs spans" hides three steps
where offsets can drift:

1. **Normalise to NFC.** Once, at ingest. Every offset below refers to this string.
2. **Pre-split into tagging units** — one per Hangul syllable, Latin words and digit runs kept
   whole. Units carry `(start, end)` offsets into the text; the text itself is never modified.
3. **Tokenize and predict.** Each unit is fed as a pre-split word. The model emits one label
   distribution per subword; we read the **argmax of each unit's first subword**, which is the
   position the loss supervised.
4. **Decode BIO to spans.** A `B-X` opens a span, matching `I-X` extend it, anything else closes
   it. The span's character offsets come from the *units*, never from the tokenizer.
5. **Resolve overlaps.** Longest span wins; ties break by schema priority
   `RRN > CARD > PHONE > EMAIL > ADDRESS > ORG > PER`. Output spans never overlap.
6. **Redact right-to-left.** A placeholder is almost never the same length as the entity it
   replaces, so substituting left-to-right would invalidate every later offset the moment the
   first one landed.

Step 4 is where most implementations go wrong. Reading offsets from
`return_offsets_mapping` scored a *known-correct* model 0/6 in testing, because XLM-R emits a
lone `▁` token whose offset points at the following character.

## What the output does not include

- **No confidence scores.** The operating point is plain argmax. A production redaction tool
  should expose a threshold and sit further toward recall — see the design doc's
  precision/recall section, which argues the shipped balance is not the right one.
- **No overlapping or nested spans.** An ORG inside an ADDRESS is part of that address.
- **No detection of types outside the seven.** Passports, bank accounts, IP addresses and
  credentials are out of scope and will be silently ignored.
- **No document structure.** Input is treated as independent sentences.

## Guarantees, verified rather than asserted

**No network at inference.** `HF_HUB_OFFLINE` is set before transformers is imported, so a hub
call raises rather than silently succeeding on a connected machine. Verified by pointing the
hub at a dead port:

```
$ HF_ENDPOINT=http://127.0.0.1:1 uv run --frozen python scripts/redact.py \
      --weights models/pii-xlmr-v2 --text "김철수는 학생입니다" --json
{
  "device": "cpu",
  "ms_per_sentence": 29.32,
  "results": [
    {
      "text": "김철수는 학생입니다",
      "spans": [
        {
          "start": 0,
          "end": 3,
          "label": "PER",
          "text": "김철수"
        }
      ],
      "redacted": "[PER]는 학생입니다"
    }
  ]
}
```

**CPU only.** The device is CPU unconditionally; there is deliberately no flag to change it,
because a switch that quietly promoted it to MPS would make the claim untestable. Verified with
the accelerator disabled:

```
$ PYTORCH_MPS_DISABLE=1 uv run --frozen python scripts/redact.py \
      --weights models/pii-xlmr-v2 --text "담당 박지은이 확인했습니다" --json
{
  "device": "cpu",
  "ms_per_sentence": 31.66,
  "results": [
    {
      "text": "담당 박지은이 확인했습니다",
      "spans": [
        {
          "start": 3,
          "end": 6,
          "label": "PER",
          "text": "박지은"
        }
      ],
      "redacted": "담당 [PER]이 확인했습니다"
    }
  ]
}
```

**Latency: 7.3 ms/sentence** on CPU over the ten-sentence batch above, single-threaded on an
M3 Pro. Inference is also bitwise reproducible — forward passes are identical across repeats on
both CPU and MPS, even though the *training* that produced the weights is not.

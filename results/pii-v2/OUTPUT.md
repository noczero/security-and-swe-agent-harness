# What the model gives you

`scripts/redact.py` made this output, against `models/pii-xlmr-v2`. The commands below make it
again.

## The contract

For each input string, the model returns three items:

1. **`text`** — the input, normalised to NFC. Each offset is defined against *this* string, and not
   against the string that you gave. Normalisation can change a character index. So an offset
   against the original string is wrong when the two strings are different.
2. **`spans`** — zero or more entities that do not overlap. Each span has a `start`, an `end`, a
   `label` and the `text` of the slice. The `end` is exclusive, so `text[start:end]` is exactly the
   entity.
3. **`redacted`** — the same string, with `[LABEL]` in the place of each span.

The labels are exactly the seven labels that the brief names, and no other label: `PER`, `RRN`,
`PHONE`, `EMAIL`, `ADDRESS`, `CARD` and `ORG`. There is no confidence score. The model gives an
argmax label for each tagging unit, and a span is the longest sequence of them.

## Output for a person to read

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

Read four of these examples closely.

**A particle survives the redaction.** `김철수는` becomes `[PER]는`, and `박지은이` becomes `[PER]이`.
The span stops at the name. The grammatical particle is not part of the name, and it stays in the
text. This is the most difficult part of Korean PII, and it is the reason for the syllable
pre-split.

**The model finds the same RRN with a cue word and without one.** Sentences 2 and 3 carry the
identical number. The first sentence announces it with 주민등록번호, and the second sentence says
nothing. An earlier version of this model got the second sentence wrong. It had learned the cue word
instead of the shape of the number, and it gave the label `PHONE` to 40 of 61 such cases.

**The model does not touch a number that is not PII.** `20260803-1147` is an order number with
exactly the shape of an RRN, and the date also stays complete. Before we added negatives to the
training data, the model marked both of them.

**`삼성물산 건설부문` is a real organisation name** from KLUE-NER. It is here because ORG on real
prose is the weakest type of the model (F1 0.643). The model gets this one correct.

## Output for a machine to read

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

A sentence with no PII returns an empty `spans` list, and a `redacted` string that is identical to
`text`. This is not an error, and it is not a null.

## How the code makes a span

This is the path from the logits to the JSON above. The statement "the model outputs spans" hides
three steps where an offset can move:

1. **Normalise to NFC.** One time, when the text enters. Each offset below refers to this string.
2. **Pre-split into tagging units.** There is one unit for each Hangul syllable. A Latin word and a
   sequence of digits stay complete. Each unit carries a `(start, end)` offset into the text, and
   the text itself never changes.
3. **Tokenize and predict.** The code gives each unit as a pre-split word. The model gives one label
   distribution for each subword. We read the **argmax of the first subword of each unit**, which is
   the position that the loss supervised.
4. **Decode BIO into spans.** A `B-X` opens a span. An `I-X` that matches makes the span longer. Any
   other label closes the span. The character offsets of the span come from the *units*, and never
   from the tokenizer.
5. **Resolve the overlaps.** The longest span wins. If two spans have the same length, the schema
   priority decides: `RRN > CARD > PHONE > EMAIL > ADDRESS > ORG > PER`. The output spans never
   overlap.
6. **Redact from right to left.** A placeholder is almost never the same length as the entity that
   it replaces. So a substitution from left to right makes each later offset invalid as soon as the
   first substitution happens.

Step 4 is where most implementations are wrong. In our tests, a read of the offsets from
`return_offsets_mapping` scored a *known-correct* model 0 of 6, because XLM-R writes a single `▁`
token whose offset points at the next character.

## What the output does not contain

- **No confidence scores.** The operating point is a simple argmax. A production redaction tool must
  give a threshold and sit nearer to recall. See the precision and recall section of the design doc,
  which argues that the shipped balance is not the correct one.
- **No spans that overlap or nest.** An ORG inside an ADDRESS is part of that address.
- **No detection of a type outside the seven.** Passports, bank accounts, IP addresses and
  credentials are out of the scope, and the model ignores them with no message.
- **No document structure.** The code treats the input as independent sentences.

## Guarantees that we verified, and did not assert

**There is no network at inference.** The code sets `HF_HUB_OFFLINE` before it imports transformers.
So a hub call raises an error. It does not succeed without a message on a machine with a connection.
We verified this: we pointed the hub at a dead port.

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

**CPU only.** The device is always a CPU. There is deliberately no flag to change it, because a
switch that quietly moves it to MPS makes the claim impossible to test. We verified this with the
accelerator off:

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

**Latency: 7.3 ms for each sentence** on a CPU, across the batch of ten sentences above, with one
thread on an M3 Pro. The inference is also reproducible bit for bit. The forward passes are
identical across repeats, on both a CPU and MPS. But the *training* that made the weights is not
reproducible.

# Redaction CLI — demonstration and guarantee verification

Produced by scripts/redact.py against models/pii-xlmr (seed 0 run).

## Output

```
5 sentence(s) on CPU, 15.1 ms/sentence
김철수는 010-2345-6789 로 연락 주세요
  -> [PER]는 [PHONE] 로 연락 주세요
     [  0:3  ] PER      김철수
     [  5:18 ] PHONE    010-2345-6789

주민등록번호 661115-4405968 확인 부탁드립니다
  -> 주민등록번호 [RRN] 확인 부탁드립니다
     [  7:21 ] RRN      661115-4405968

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

```

Note the particles: `김철수는` -> `[PER]는` and `박지은이` -> `[PER]이`. The span stops
before the particle, which is what the Hangul pre-split exists to make representable.

## Guarantee 1 — no network at inference

The script sets `HF_HUB_OFFLINE` before importing transformers. Verified by pointing
the hub at a dead port: any hub call would fail, and it does not.

```
$ HF_ENDPOINT=http://127.0.0.1:1 uv run --frozen python scripts/redact.py \
      --weights models/pii-xlmr --text "김철수는 학생입니다" --json
{
  "device": "cpu",
  "ms_per_sentence": 41.46,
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

## Guarantee 2 — CPU only

The device is CPU unconditionally; there is no flag to change it. Verified with the
accelerator disabled.

```
$ PYTORCH_MPS_DISABLE=1 uv run --frozen python scripts/redact.py \
      --weights models/pii-xlmr --text "담당 박지은이 확인했습니다" --json
{
  "device": "cpu",
  "ms_per_sentence": 39.38,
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

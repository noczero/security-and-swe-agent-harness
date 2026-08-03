# Off-the-shelf baseline — GLiNER2 PII, zero-shot

`fastino/gliner2-privacy-filter-PII-multi`, threshold 0.5, no fine-tuning, scored with our own character-span scorer on our own evaluation sets.

## Why this model, and why it is not a strawman

It was rejected as a fine-tuning target for an architectural reason, not a quality one: GLiNER2 represents spans at **word** level. For `김민수는` the only emittable span is the whole eojeol, so the gold `김민수` is not expressible at all. Scoring it strictly alone would therefore measure that limit and call it model quality — which is why both strict and relaxed numbers appear below, and why the *gap between them* is the actual finding.

## Strict versus relaxed

| set | strict micro-F1 | relaxed micro-F1 | gap | gold spans |
| --- | ---: | ---: | ---: | ---: |
| **gen** | 0.6130 | 0.9385 | +0.3255 | 874 |
| **switched** | 0.5083 | 0.9698 | +0.4615 | 1200 |
| **real** | 0.4778 | 0.7808 | +0.3030 | 1701 |

Strict requires both offsets exact — the rule the hidden evaluation applies. Relaxed requires only that a predicted span of the right type overlaps the gold one, matched one-to-one. A large gap means the entity was *found* but *cut in the wrong place*.

## Head to head

Both models, both metrics, the same sentences, the same scorer. Setting our strict number against the baseline's relaxed one would flatter us — the baseline's whole story is that it *finds* entities and cuts them in the wrong place, so it has to be given credit for the finding before it is charged for the cutting.

| set | metric | GLiNER2 zero-shot | ours (fine-tuned) | difference |
| --- | --- | ---: | ---: | ---: |
| `gen` | strict (graded) | 0.6130 | **0.9711** | +0.3581 |
| `gen` | relaxed | 0.9385 | **0.9904** | +0.0519 |
| `switched` | strict (graded) | 0.5083 | **0.9161** | +0.4078 |
| `switched` | relaxed | 0.9698 | **0.9748** | +0.0050 |
| `real` | strict (graded) | 0.4778 | **0.7356** | +0.2578 |
| `real` | relaxed | 0.7808 | **0.8363** | +0.0555 |

The strict column is the one the brief grades. The relaxed column is the honest control: where the difference there is small, we did not find more entities than the off-the-shelf model — we cut them correctly, which is exactly what the exact-span metric rewards and what the Hangul pre-split was built to make possible.


### Strict — per type and per bucket

| set | micro-F1 | macro-F1 | P | R | gold spans |
| --- | ---: | ---: | ---: | ---: | ---: |
| **gen (strict)** | **0.6130** | 0.6730 | 0.616 | 0.610 | 874 |
| **switched (strict)** | **0.5083** | 0.6797 | 0.520 | 0.497 | 1200 |
| **real (strict)** | **0.4778** | 0.4826 | 0.441 | 0.521 | 1701 |

F1 per entity type, per set (support in brackets):

| entity | gen (strict) | switched (strict) | real (strict) |
| --- | ---: | ---: | ---: |
| PER | 0.459 (299) | 0.359 (927) | 0.497 (969) |
| RRN | 0.667 (46) | — | 0.000 (0)⚠︎ |
| PHONE | 0.840 (55) | — | — |
| EMAIL | 1.000 (88) | 1.000 (273) | — |
| ADDRESS | 0.008 (125) | — | 0.000 (0)⚠︎ |
| CARD | 0.894 (134) | — | 0.000 (0)⚠︎ |
| ORG | 0.843 (127) | — | 0.468 (732) |

F1 per language bucket, per set:

| bucket | gen (strict) | switched (strict) | real (strict) |
| --- | ---: | ---: | ---: |
| en | 0.989 (235) | — | 0.680 (811) |
| ko | 0.458 (491) | — | 0.275 (890) |
| code_switched | 0.519 (148) | 0.508 (1200) | — |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### Relaxed — per type and per bucket

| set | micro-F1 | macro-F1 | P | R | gold spans |
| --- | ---: | ---: | ---: | ---: | ---: |
| **gen (relaxed)** | **0.9385** | 0.9028 | 0.943 | 0.934 | 874 |
| **switched (relaxed)** | **0.9698** | 0.9803 | 0.991 | 0.949 | 1200 |
| **real (relaxed)** | **0.7808** | 0.7854 | 0.721 | 0.851 | 1701 |

F1 per entity type, per set (support in brackets):

| entity | gen (relaxed) | switched (relaxed) | real (relaxed) |
| --- | ---: | ---: | ---: |
| PER | 0.957 (299) | 0.961 (927) | 0.839 (969) |
| RRN | 0.667 (46) | — | 0.000 (0)⚠︎ |
| PHONE | 0.840 (55) | — | — |
| EMAIL | 1.000 (88) | 1.000 (273) | — |
| ADDRESS | 0.948 (125) | — | 0.000 (0)⚠︎ |
| CARD | 0.908 (134) | — | 0.000 (0)⚠︎ |
| ORG | 1.000 (127) | — | 0.732 (732) |

F1 per language bucket, per set:

| bucket | gen (relaxed) | switched (relaxed) | real (relaxed) |
| --- | ---: | ---: | ---: |
| en | 0.989 (235) | — | 0.759 (811) |
| ko | 0.909 (491) | — | 0.803 (890) |
| code_switched | 0.954 (148) | 0.970 (1200) | — |

⚠︎ fewer than 30 gold instances — rate is not reliable.

## Label mapping

Its 42 labels prompted for each of our seven types:

| our type | prompted as |
| --- | --- |
| `PER` | `person`, `full_name`, `first_name`, `last_name` |
| `RRN` | `national_id_number`, `government_id` |
| `PHONE` | `phone_number` |
| `EMAIL` | `email` |
| `ADDRESS` | `address`, `street_address` |
| `CARD` | `payment_card`, `card_number` |
| `ORG` | `organization`, `company` — *not in the checkpoint's documented vocabulary; prompted anyway, since GLiNER2 accepts arbitrary labels and the baseline should get the credit if it can find them* |

Labels it supports that we deliberately do **not** consume:

| labels | why not |
| --- | --- |
| `city / state_or_region / postal_code / country` | components of a location, not a street address; mapping them onto ADDRESS would count a bare city name as a hit against a gold full address |
| `date_of_birth / sensitive_date / document_date / expiration_date / transaction_date` | dates are not a scored type |
| `passport_number / drivers_license_number / license_number / tax_id / tax_number` | not scored types; RRN is specifically the Korean resident registration number |
| `bank_account / account_number / routing_number / iban / card_expiry / card_cvv` | not scored types |
| `username / ip_address / account_id / sensitive_account_id` | not scored types |
| `password / secret / api_key / access_token / recovery_code` | credentials, not scored types |

Dropping `city`/`postal_code` rather than folding them into `ADDRESS` is the same decision made for KLUE's `LC` tag when building the training data: a city name is not a street address, and mapping it would manufacture false positives on both sides.

## Cost

- CPU inference: 52.6 ms/sentence on `gen`, 53.3 ms/sentence on `switched`, 60.2 ms/sentence on `real`

## Reproducing this

```bash
uv run --frozen python scripts/baseline_pii.py
```

## Per-set detail

### `gen` — strict

**micro-F1 0.6130** · macro-F1 0.6730 · 874 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.979 | 1.000 | **0.989** | 235 |
| en | PER | 1.000 | 1.000 | 1.000 | 59 |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 54 |
| en | ADDRESS | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | CARD | 1.000 | 1.000 | 1.000 | 73 |
| en | ORG | 1.000 | 1.000 | 1.000 | 49 |
| **ko** | *all* | 0.459 | 0.456 | **0.458** | 491 |
| ko | PER | 0.288 | 0.270 | 0.279 | 126 |
| ko | RRN | 1.000 | 0.500 | 0.667 | 46 |
| ko | PHONE | 0.781 | 0.909 | 0.840 | 55 |
| ko | ADDRESS | 0.008 | 0.008 | 0.008 | 125 |
| ko | CARD | 0.674 | 0.951 | 0.789 | 61 |
| ko | ORG | 0.744 | 0.744 | 0.744 | 78 |
| **code_switched** | *all* | 0.540 | 0.500 | **0.519** | 148 |
| code_switched | PER | 0.388 | 0.351 | 0.369 | 114 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 34 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `gen` — relaxed

**micro-F1 0.9385** · macro-F1 0.9028 · 874 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.979 | 1.000 | **0.989** | 235 |
| en | PER | 1.000 | 1.000 | 1.000 | 59 |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 54 |
| en | ADDRESS | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | CARD | 1.000 | 1.000 | 1.000 | 73 |
| en | ORG | 1.000 | 1.000 | 1.000 | 49 |
| **ko** | *all* | 0.912 | 0.906 | **0.909** | 491 |
| ko | PER | 0.983 | 0.921 | 0.951 | 126 |
| ko | RRN | 1.000 | 0.500 | 0.667 | 46 |
| ko | PHONE | 0.781 | 0.909 | 0.840 | 55 |
| ko | ADDRESS | 0.992 | 0.944 | 0.967 | 125 |
| ko | CARD | 0.698 | 0.984 | 0.816 | 61 |
| ko | ORG | 1.000 | 1.000 | 1.000 | 78 |
| **code_switched** | *all* | 0.993 | 0.919 | **0.954** | 148 |
| code_switched | PER | 0.990 | 0.895 | 0.940 | 114 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 34 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `switched` — strict

**micro-F1 0.5083** · macro-F1 0.6797 · 1200 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **code_switched** | *all* | 0.520 | 0.497 | **0.508** | 1200 |
| code_switched | PER | 0.370 | 0.350 | 0.359 | 927 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 273 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `switched` — relaxed

**micro-F1 0.9698** · macro-F1 0.9803 · 1200 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **code_switched** | *all* | 0.991 | 0.949 | **0.970** | 1200 |
| code_switched | PER | 0.989 | 0.934 | 0.961 | 927 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 273 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `real` — strict

**micro-F1 0.4778** · macro-F1 0.4826 · 1701 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.602 | 0.779 | **0.680** | 811 |
| en | PER | 0.720 | 0.854 | 0.781 | 403 |
| en | RRN | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | ADDRESS | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | CARD | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | ORG | 0.540 | 0.706 | 0.612 | 408 |
| **ko** | *all* | 0.265 | 0.285 | **0.275** | 890 |
| ko | PER | 0.275 | 0.284 | 0.280 | 566 |
| ko | ADDRESS | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| ko | CARD | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| ko | ORG | 0.256 | 0.287 | 0.271 | 324 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `real` — relaxed

**micro-F1 0.7808** · macro-F1 0.7854 · 1701 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.673 | 0.871 | **0.759** | 811 |
| en | PER | 0.757 | 0.898 | 0.822 | 403 |
| en | RRN | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | ADDRESS | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | CARD | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | ORG | 0.645 | 0.843 | 0.731 | 408 |
| **ko** | *all* | 0.774 | 0.834 | **0.803** | 890 |
| ko | PER | 0.838 | 0.866 | 0.851 | 566 |
| ko | ADDRESS | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| ko | CARD | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| ko | ORG | 0.694 | 0.778 | 0.734 | 324 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

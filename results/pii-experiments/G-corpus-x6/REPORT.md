# PII tagger — training run

`FacebookAI/xlm-roberta-base`, seed 0, trained on 22348 examples (3 epochs, 4191 steps) in 30.9 min on mps.

## Sets, and what each one is worth

| set | what it measures |
| --- | --- |
| `dev` **(optimistic)** | Same pools and scaffolds as training. Measures memorisation as much as skill. |
| `gen` | Held-out entity pools and held-out scaffolds. Used to choose between configurations, so it is a development set — not an untouched one. |
| `switched` | Built by us; no public EN-KO code-switched NER benchmark exists. |
| `real` | Public corpus rows quarantined from training; manifest records 452 held-out indices. |

### All sets, side by side

| set | micro-F1 | macro-F1 | P | R | gold spans |
| --- | ---: | ---: | ---: | ---: | ---: |
| **dev** | **1.0000** | 1.0000 | 1.000 | 1.000 | 424 |
| **gen** | **0.9687** | 0.9714 | 0.947 | 0.992 | 874 |
| **switched** | **0.9745** | 0.9837 | 0.970 | 0.979 | 800 |
| **real** | **0.7029** | 0.6841 | 0.690 | 0.716 | 804 |

F1 per entity type, per set (support in brackets):

| entity | dev | gen | switched | real |
| --- | ---: | ---: | ---: | ---: |
| PER | 1.000 (120) | 0.933 (299) | 0.967 (627) | 0.765 (485) |
| RRN | 1.000 (33) | 0.902 (46) | — | — |
| PHONE | 1.000 (30) | 0.965 (55) | — | — |
| EMAIL | 1.000 (48) | 1.000 (88) | 1.000 (173) | — |
| ADDRESS | 1.000 (54) | 1.000 (125) | — | — |
| CARD | 1.000 (74) | 1.000 (134) | — | — |
| ORG | 1.000 (65) | 1.000 (127) | — | 0.603 (319) |

F1 per language bucket, per set:

| bucket | dev | gen | switched | real |
| --- | ---: | ---: | ---: | ---: |
| en | 1.000 (133) | 0.992 (235) | — | 0.740 (411) |
| ko | 1.000 (243) | 0.953 (491) | — | 0.664 (393) |
| code_switched | 1.000 (48) | 0.987 (148) | 0.974 (800) | — |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### The DEV-to-GEN gap

DEV micro-F1 1.0000 · GEN micro-F1 0.9687 · **gap +0.0313**.

DEV reuses the training entity pools and the training sentence scaffolds; GEN reuses neither. The gap is therefore a property of the *data*, not of the model: it is how much of the DEV score comes from having seen these exact entities in these exact frames. A small gap means the entities were learned. A large one means the frames were memorised — which is what the pipeline proof's F1 = 1.000 actually measured.

### Leakage, checked rather than promised

GEN shares **0** entity surfaces with our generator's training half. That is asserted in code and the run aborts if it is ever non-zero — it has already caught one real leak, where English organisation names were a module constant rather than a partitioned pool.

### A caveat on REAL

The public corpora are general NER, not PII, so only `PER` and `ORG` transfer. REAL therefore says nothing about `RRN`, `CARD`, `PHONE`, `EMAIL` or `ADDRESS`, and its micro-F1 is not comparable with the synthetic sets' — it is a different mix of types over naturally-occurring text.

## Determinism, measured

Not measured this run (`--skip-determinism`).

## Cost

- Wall clock: **31.4 min** end to end
- Peak MPS driver allocation: **14.86 GB**
- Peak process RSS: **2.01 GB**
- CPU inference: 5.05 ms/sentence on `dev`, 4.65 ms/sentence on `gen`, 4.83 ms/sentence on `switched`, 16.83 ms/sentence on `real`

## Reproducing this

```bash
uv sync --frozen
uv run --frozen python scripts/train_pii.py
```

Environment recorded in `metrics.json`: torch 2.13.0, transformers 5.14.1, `uv.lock` sha256 `4496d73eb5bcc9b4`.

## Per-set detail

### `dev`

**micro-F1 1.0000** · macro-F1 1.0000 · 424 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 1.000 | 1.000 | **1.000** | 133 |
| en | PER | 1.000 | 1.000 | 1.000 | 29 ⚠︎ |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 32 |
| en | CARD | 1.000 | 1.000 | 1.000 | 36 |
| en | ORG | 1.000 | 1.000 | 1.000 | 36 |
| **ko** | *all* | 1.000 | 1.000 | **1.000** | 243 |
| ko | PER | 1.000 | 1.000 | 1.000 | 59 |
| ko | RRN | 1.000 | 1.000 | 1.000 | 33 |
| ko | PHONE | 1.000 | 1.000 | 1.000 | 30 |
| ko | ADDRESS | 1.000 | 1.000 | 1.000 | 54 |
| ko | CARD | 1.000 | 1.000 | 1.000 | 38 |
| ko | ORG | 1.000 | 1.000 | 1.000 | 29 ⚠︎ |
| **code_switched** | *all* | 1.000 | 1.000 | **1.000** | 48 |
| code_switched | PER | 1.000 | 1.000 | 1.000 | 32 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 16 ⚠︎ |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `gen`

**micro-F1 0.9687** · macro-F1 0.9714 · 874 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.983 | 1.000 | **0.992** | 235 |
| en | PER | 1.000 | 1.000 | 1.000 | 59 |
| en | PHONE | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 54 |
| en | CARD | 1.000 | 1.000 | 1.000 | 73 |
| en | ORG | 1.000 | 1.000 | 1.000 | 49 |
| **ko** | *all* | 0.920 | 0.988 | **0.953** | 491 |
| ko | PER | 0.789 | 0.952 | 0.863 | 126 |
| ko | RRN | 0.821 | 1.000 | 0.902 | 46 |
| ko | PHONE | 1.000 | 1.000 | 1.000 | 55 |
| ko | ADDRESS | 1.000 | 1.000 | 1.000 | 125 |
| ko | CARD | 1.000 | 1.000 | 1.000 | 61 |
| ko | ORG | 1.000 | 1.000 | 1.000 | 78 |
| **code_switched** | *all* | 0.980 | 0.993 | **0.987** | 148 |
| code_switched | PER | 0.974 | 0.991 | 0.983 | 114 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 34 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `switched`

**micro-F1 0.9745** · macro-F1 0.9837 · 800 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **code_switched** | *all* | 0.970 | 0.979 | **0.974** | 800 |
| code_switched | PER | 0.962 | 0.973 | 0.967 | 627 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 173 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `real`

**micro-F1 0.7029** · macro-F1 0.6841 · 804 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.726 | 0.754 | **0.740** | 411 |
| en | PER | 0.824 | 0.871 | 0.847 | 232 |
| en | ORG | 0.593 | 0.603 | 0.598 | 179 |
| **ko** | *all* | 0.652 | 0.677 | **0.664** | 393 |
| ko | PER | 0.659 | 0.727 | 0.692 | 253 |
| ko | ORG | 0.636 | 0.586 | 0.610 | 140 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

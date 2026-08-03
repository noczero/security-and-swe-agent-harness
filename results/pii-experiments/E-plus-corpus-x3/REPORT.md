# PII tagger — training run

`FacebookAI/xlm-roberta-base`, seed 0, trained on 16924 examples (3 epochs, 3174 steps) in 21.4 min on mps.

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
| **gen** | **0.9622** | 0.9735 | 0.949 | 0.976 | 874 |
| **switched** | **0.9381** | 0.9574 | 0.948 | 0.929 | 800 |
| **real** | **0.7015** | 0.6784 | 0.671 | 0.735 | 804 |

F1 per entity type, per set (support in brackets):

| entity | dev | gen | switched | real |
| --- | ---: | ---: | ---: | ---: |
| PER | 1.000 (120) | 0.922 (299) | 0.923 (627) | 0.803 (485) |
| RRN | 1.000 (33) | 1.000 (46) | — | — |
| PHONE | 1.000 (30) | 0.945 (55) | — | — |
| EMAIL | 1.000 (48) | 0.983 (88) | 0.991 (173) | — |
| ADDRESS | 1.000 (54) | 1.000 (125) | — | — |
| CARD | 1.000 (74) | 1.000 (134) | — | — |
| ORG | 1.000 (65) | 0.965 (127) | — | 0.554 (319) |

F1 per language bucket, per set:

| bucket | dev | gen | switched | real |
| --- | ---: | ---: | ---: | ---: |
| en | 1.000 (133) | 1.000 (235) | — | 0.741 (411) |
| ko | 1.000 (243) | 0.954 (491) | — | 0.659 (393) |
| code_switched | 1.000 (48) | 0.928 (148) | 0.938 (800) | — |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### The DEV-to-GEN gap

DEV micro-F1 1.0000 · GEN micro-F1 0.9622 · **gap +0.0378**.

DEV reuses the training entity pools and the training sentence scaffolds; GEN reuses neither. The gap is therefore a property of the *data*, not of the model: it is how much of the DEV score comes from having seen these exact entities in these exact frames. A small gap means the entities were learned. A large one means the frames were memorised — which is what the pipeline proof's F1 = 1.000 actually measured.

### Leakage, checked rather than promised

GEN shares **0** entity surfaces with our generator's training half. That is asserted in code and the run aborts if it is ever non-zero — it has already caught one real leak, where English organisation names were a module constant rather than a partitioned pool.

### A caveat on REAL

The public corpora are general NER, not PII, so only `PER` and `ORG` transfer. REAL therefore says nothing about `RRN`, `CARD`, `PHONE`, `EMAIL` or `ADDRESS`, and its micro-F1 is not comparable with the synthetic sets' — it is a different mix of types over naturally-occurring text.

## Determinism, measured

Not measured this run (`--skip-determinism`).

## Cost

- Wall clock: **21.9 min** end to end
- Peak MPS driver allocation: **10.38 GB**
- Peak process RSS: **2.42 GB**
- CPU inference: 4.62 ms/sentence on `dev`, 4.58 ms/sentence on `gen`, 4.95 ms/sentence on `switched`, 16.5 ms/sentence on `real`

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

**micro-F1 0.9622** · macro-F1 0.9735 · 874 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 1.000 | 1.000 | **1.000** | 235 |
| en | PER | 1.000 | 1.000 | 1.000 | 59 |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 54 |
| en | CARD | 1.000 | 1.000 | 1.000 | 73 |
| en | ORG | 1.000 | 1.000 | 1.000 | 49 |
| **ko** | *all* | 0.929 | 0.982 | **0.954** | 491 |
| ko | PER | 0.805 | 0.984 | 0.886 | 126 |
| ko | RRN | 1.000 | 1.000 | 1.000 | 46 |
| ko | PHONE | 0.945 | 0.945 | 0.945 | 55 |
| ko | ADDRESS | 1.000 | 1.000 | 1.000 | 125 |
| ko | CARD | 1.000 | 1.000 | 1.000 | 61 |
| ko | ORG | 0.949 | 0.949 | 0.949 | 78 |
| **code_switched** | *all* | 0.938 | 0.919 | **0.928** | 148 |
| code_switched | PER | 0.929 | 0.921 | 0.925 | 114 |
| code_switched | EMAIL | 1.000 | 0.912 | 0.954 | 34 |
| code_switched | ORG | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `switched`

**micro-F1 0.9381** · macro-F1 0.9574 · 800 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **code_switched** | *all* | 0.948 | 0.929 | **0.938** | 800 |
| code_switched | PER | 0.933 | 0.914 | 0.923 | 627 |
| code_switched | EMAIL | 1.000 | 0.983 | 0.991 | 173 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `real`

**micro-F1 0.7015** · macro-F1 0.6784 · 804 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.703 | 0.783 | **0.741** | 411 |
| en | PER | 0.845 | 0.892 | 0.868 | 232 |
| en | ORG | 0.540 | 0.642 | 0.587 | 179 |
| **ko** | *all* | 0.636 | 0.684 | **0.659** | 393 |
| ko | PER | 0.721 | 0.767 | 0.743 | 253 |
| ko | ORG | 0.487 | 0.536 | 0.510 | 140 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

# PII tagger — training run

`FacebookAI/xlm-roberta-base`, seed 0 — **evaluation only**, scoring previously trained weights.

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
| **dev** | **1.0000** | 1.0000 | 1.000 | 1.000 | 436 |
| **gen** | **0.9471** | 0.9624 | 0.914 | 0.983 | 874 |
| **switched** | **0.9687** | 0.9800 | 0.970 | 0.968 | 800 |
| **real** | **0.5953** | 0.5896 | 0.515 | 0.705 | 804 |

F1 per entity type, per set (support in brackets):

| entity | dev | gen | switched | real |
| --- | ---: | ---: | ---: | ---: |
| PER | 1.000 (139) | 0.918 (299) | 0.960 (627) | 0.710 (485) |
| RRN | 1.000 (29)⚠︎ | 0.968 (46) | — | — |
| PHONE | 1.000 (27)⚠︎ | 0.991 (55) | — | — |
| EMAIL | 1.000 (52) | 1.000 (88) | 1.000 (173) | — |
| ADDRESS | 1.000 (63) | 1.000 (125) | — | — |
| CARD | 1.000 (61) | 1.000 (134) | — | — |
| ORG | 1.000 (65) | 0.859 (127) | — | 0.469 (319) |

F1 per language bucket, per set:

| bucket | dev | gen | switched | real |
| --- | ---: | ---: | ---: | ---: |
| en | 1.000 (117) | 0.992 (235) | — | 0.617 (411) |
| ko | 1.000 (247) | 0.919 (491) | — | 0.570 (393) |
| code_switched | 1.000 (72) | 0.976 (148) | 0.969 (800) | — |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### The DEV-to-GEN gap

DEV micro-F1 1.0000 · GEN micro-F1 0.9471 · **gap +0.0529**.

DEV reuses the training entity pools and the training sentence scaffolds; GEN reuses neither. The gap is therefore a property of the *data*, not of the model: it is how much of the DEV score comes from having seen these exact entities in these exact frames. A small gap means the entities were learned. A large one means the frames were memorised — which is what the pipeline proof's F1 = 1.000 actually measured.

### Leakage, checked rather than promised

GEN shares **0** entity surfaces with our generator's training half. That is asserted in code and the run aborts if it is ever non-zero — it has already caught one real leak, where English organisation names were a module constant rather than a partitioned pool.

### A caveat on REAL

The public corpora are general NER, not PII, so only `PER` and `ORG` transfer. REAL therefore says nothing about `RRN`, `CARD`, `PHONE`, `EMAIL` or `ADDRESS`, and its micro-F1 is not comparable with the synthetic sets' — it is a different mix of types over naturally-occurring text.

## Determinism, measured

Not measured this run (`--skip-determinism`).

## Cost

- Wall clock: **0.4 min** end to end
- Peak MPS driver allocation: **n/a GB**
- Peak process RSS: **1.98 GB**
- CPU inference: 5.65 ms/sentence on `dev`, 4.77 ms/sentence on `gen`, 4.91 ms/sentence on `switched`, 16.75 ms/sentence on `real`

## Reproducing this

```bash
uv sync --frozen
uv run --frozen python scripts/train_pii.py
```

Environment recorded in `metrics.json`: torch 2.13.0, transformers 5.14.1, `uv.lock` sha256 `4496d73eb5bcc9b4`.

## Per-set detail

### `dev`

**micro-F1 1.0000** · macro-F1 1.0000 · 436 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 1.000 | 1.000 | **1.000** | 117 |
| en | PER | 1.000 | 1.000 | 1.000 | 29 ⚠︎ |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 29 ⚠︎ |
| en | CARD | 1.000 | 1.000 | 1.000 | 27 ⚠︎ |
| en | ORG | 1.000 | 1.000 | 1.000 | 32 |
| **ko** | *all* | 1.000 | 1.000 | **1.000** | 247 |
| ko | PER | 1.000 | 1.000 | 1.000 | 61 |
| ko | RRN | 1.000 | 1.000 | 1.000 | 29 ⚠︎ |
| ko | PHONE | 1.000 | 1.000 | 1.000 | 27 ⚠︎ |
| ko | ADDRESS | 1.000 | 1.000 | 1.000 | 63 |
| ko | CARD | 1.000 | 1.000 | 1.000 | 34 |
| ko | ORG | 1.000 | 1.000 | 1.000 | 33 |
| **code_switched** | *all* | 1.000 | 1.000 | **1.000** | 72 |
| code_switched | PER | 1.000 | 1.000 | 1.000 | 49 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 23 ⚠︎ |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `gen`

**micro-F1 0.9471** · macro-F1 0.9624 · 874 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.983 | 1.000 | **0.992** | 235 |
| en | PER | 1.000 | 1.000 | 1.000 | 59 |
| en | RRN | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | PHONE | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 54 |
| en | CARD | 1.000 | 1.000 | 1.000 | 73 |
| en | ORG | 1.000 | 1.000 | 1.000 | 49 |
| **ko** | *all* | 0.868 | 0.976 | **0.919** | 491 |
| ko | PER | 0.773 | 0.921 | 0.841 | 126 |
| ko | RRN | 1.000 | 1.000 | 1.000 | 46 |
| ko | PHONE | 1.000 | 1.000 | 1.000 | 55 |
| ko | ADDRESS | 1.000 | 1.000 | 1.000 | 125 |
| ko | CARD | 1.000 | 1.000 | 1.000 | 61 |
| ko | ORG | 0.661 | 0.974 | 0.788 | 78 |
| **code_switched** | *all* | 0.973 | 0.980 | **0.976** | 148 |
| code_switched | PER | 0.965 | 0.974 | 0.969 | 114 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 34 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `switched`

**micro-F1 0.9687** · macro-F1 0.9800 · 800 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **code_switched** | *all* | 0.970 | 0.968 | **0.969** | 800 |
| code_switched | PER | 0.962 | 0.959 | 0.960 | 627 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 173 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `real`

**micro-F1 0.5953** · macro-F1 0.5896 · 804 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.520 | 0.759 | **0.617** | 411 |
| en | PER | 0.779 | 0.776 | 0.778 | 232 |
| en | ORG | 0.358 | 0.737 | 0.482 | 179 |
| **ko** | *all* | 0.509 | 0.649 | **0.570** | 393 |
| ko | PER | 0.619 | 0.688 | 0.652 | 253 |
| ko | ORG | 0.368 | 0.579 | 0.450 | 140 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

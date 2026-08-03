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
| **dev** | **0.9215** | 0.9125 | 0.901 | 0.943 | 436 |
| **gen** | **0.8227** | 0.8439 | 0.773 | 0.879 | 874 |
| **switched** | **0.6230** | 0.7601 | 0.627 | 0.619 | 800 |
| **real** | **0.6873** | 0.6700 | 0.714 | 0.663 | 804 |

F1 per entity type, per set (support in brackets):

| entity | dev | gen | switched | real |
| --- | ---: | ---: | ---: | ---: |
| PER | 0.935 (139) | 0.734 (299) | 0.520 (627) | 0.778 (485) |
| RRN | 0.737 (29)⚠︎ | 0.453 (46) | — | — |
| PHONE | 0.943 (27)⚠︎ | 0.935 (55) | — | — |
| EMAIL | 1.000 (52) | 1.000 (88) | 1.000 (173) | — |
| ADDRESS | 0.892 (63) | 1.000 (125) | — | — |
| CARD | 0.933 (61) | 0.975 (134) | — | — |
| ORG | 0.947 (65) | 0.811 (127) | 0.000 (0)⚠︎ | 0.562 (319) |

F1 per language bucket, per set:

| bucket | dev | gen | switched | real |
| --- | ---: | ---: | ---: | ---: |
| en | 0.983 (117) | 0.918 (235) | — | 0.761 (411) |
| ko | 0.894 (247) | 0.835 (491) | — | 0.603 (393) |
| code_switched | 0.917 (72) | 0.609 (148) | 0.623 (800) | — |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### The DEV-to-GEN gap

DEV micro-F1 0.9215 · GEN micro-F1 0.8227 · **gap +0.0988**.

DEV reuses the training entity pools and the training sentence scaffolds; GEN reuses neither. The gap is therefore a property of the *data*, not of the model: it is how much of the DEV score comes from having seen these exact entities in these exact frames. A small gap means the entities were learned. A large one means the frames were memorised — which is what the pipeline proof's F1 = 1.000 actually measured.

### Leakage, checked rather than promised

GEN shares **0** entity surfaces with our generator's training half. That is asserted in code and the run aborts if it is ever non-zero — it has already caught one real leak, where English organisation names were a module constant rather than a partitioned pool.

### A caveat on REAL

The public corpora are general NER, not PII, so only `PER` and `ORG` transfer. REAL therefore says nothing about `RRN`, `CARD`, `PHONE`, `EMAIL` or `ADDRESS`, and its micro-F1 is not comparable with the synthetic sets' — it is a different mix of types over naturally-occurring text.

## Determinism, measured

Not measured this run (`--skip-determinism`).

## Cost

- Wall clock: **0.5 min** end to end
- Peak MPS driver allocation: **n/a GB**
- Peak process RSS: **1.98 GB**
- CPU inference: 5.84 ms/sentence on `dev`, 4.76 ms/sentence on `gen`, 4.96 ms/sentence on `switched`, 17.05 ms/sentence on `real`

## Reproducing this

```bash
uv sync --frozen
uv run --frozen python scripts/train_pii.py
```

Environment recorded in `metrics.json`: torch 2.13.0, transformers 5.14.1, `uv.lock` sha256 `4496d73eb5bcc9b4`.

## Per-set detail

### `dev`

**micro-F1 0.9215** · macro-F1 0.9125 · 436 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.967 | 1.000 | **0.983** | 117 |
| en | PER | 1.000 | 1.000 | 1.000 | 29 ⚠︎ |
| en | RRN | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 29 ⚠︎ |
| en | CARD | 1.000 | 1.000 | 1.000 | 27 ⚠︎ |
| en | ORG | 1.000 | 1.000 | 1.000 | 32 |
| **ko** | *all* | 0.867 | 0.923 | **0.894** | 247 |
| ko | PER | 0.951 | 0.951 | 0.951 | 61 |
| ko | RRN | 0.651 | 0.966 | 0.778 | 29 ⚠︎ |
| ko | PHONE | 0.962 | 0.926 | 0.943 | 27 ⚠︎ |
| ko | ADDRESS | 0.866 | 0.921 | 0.892 | 63 |
| ko | CARD | 0.906 | 0.853 | 0.879 | 34 |
| ko | ORG | 0.882 | 0.909 | 0.896 | 33 |
| **code_switched** | *all* | 0.917 | 0.917 | **0.917** | 72 |
| code_switched | PER | 0.878 | 0.878 | 0.878 | 49 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 23 ⚠︎ |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `gen`

**micro-F1 0.8227** · macro-F1 0.8439 · 874 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.848 | 1.000 | **0.918** | 235 |
| en | PER | 1.000 | 1.000 | 1.000 | 59 |
| en | RRN | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 54 |
| en | CARD | 0.986 | 1.000 | 0.993 | 73 |
| en | ORG | 1.000 | 1.000 | 1.000 | 49 |
| **ko** | *all* | 0.774 | 0.906 | **0.835** | 491 |
| ko | PER | 0.852 | 0.778 | 0.813 | 126 |
| ko | RRN | 0.397 | 1.000 | 0.568 | 46 |
| ko | PHONE | 0.962 | 0.909 | 0.935 | 55 |
| ko | ADDRESS | 1.000 | 1.000 | 1.000 | 125 |
| ko | CARD | 0.910 | 1.000 | 0.953 | 61 |
| ko | ORG | 0.650 | 0.833 | 0.730 | 78 |
| **code_switched** | *all* | 0.624 | 0.595 | **0.609** | 148 |
| code_switched | PER | 0.529 | 0.474 | 0.500 | 114 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 34 |
| code_switched | ORG | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `switched`

**micro-F1 0.6230** · macro-F1 0.7601 · 800 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **code_switched** | *all* | 0.627 | 0.619 | **0.623** | 800 |
| code_switched | PER | 0.527 | 0.514 | 0.520 | 627 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 173 |
| code_switched | ORG | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `real`

**micro-F1 0.6873** · macro-F1 0.6700 · 804 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.752 | 0.769 | **0.761** | 411 |
| en | PER | 0.914 | 0.871 | 0.892 | 232 |
| en | ORG | 0.573 | 0.637 | 0.603 | 179 |
| **ko** | *all* | 0.664 | 0.552 | **0.603** | 393 |
| ko | PER | 0.763 | 0.585 | 0.662 | 253 |
| ko | ORG | 0.519 | 0.493 | 0.505 | 140 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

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
| **dev** | **0.9754** | 0.9640 | 0.952 | 1.000 | 436 |
| **gen** | **0.8988** | 0.8994 | 0.849 | 0.955 | 874 |
| **switched** | **0.8451** | 0.9002 | 0.878 | 0.815 | 800 |
| **real** | **0.6927** | 0.6717 | 0.679 | 0.706 | 804 |

F1 per entity type, per set (support in brackets):

| entity | dev | gen | switched | real |
| --- | ---: | ---: | ---: | ---: |
| PER | 0.996 (139) | 0.891 (299) | 0.800 (627) | 0.771 (485) |
| RRN | 0.806 (29)⚠︎ | 0.444 (46) | — | — |
| PHONE | 1.000 (27)⚠︎ | 0.991 (55) | — | — |
| EMAIL | 1.000 (52) | 1.000 (88) | 1.000 (173) | — |
| ADDRESS | 1.000 (63) | 1.000 (125) | — | — |
| CARD | 0.946 (61) | 0.985 (134) | — | — |
| ORG | 1.000 (65) | 0.984 (127) | — | 0.573 (319) |

F1 per language bucket, per set:

| bucket | dev | gen | switched | real |
| --- | ---: | ---: | ---: | ---: |
| en | 0.983 (117) | 0.909 (235) | — | 0.770 (411) |
| ko | 0.965 (247) | 0.887 (491) | — | 0.611 (393) |
| code_switched | 1.000 (72) | 0.923 (148) | 0.845 (800) | — |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### The DEV-to-GEN gap

DEV micro-F1 0.9754 · GEN micro-F1 0.8988 · **gap +0.0766**.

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
- Peak process RSS: **1.97 GB**
- CPU inference: 5.75 ms/sentence on `dev`, 4.77 ms/sentence on `gen`, 4.96 ms/sentence on `switched`, 16.99 ms/sentence on `real`

## Reproducing this

```bash
uv sync --frozen
uv run --frozen python scripts/train_pii.py
```

Environment recorded in `metrics.json`: torch 2.13.0, transformers 5.14.1, `uv.lock` sha256 `4496d73eb5bcc9b4`.

## Per-set detail

### `dev`

**micro-F1 0.9754** · macro-F1 0.9640 · 436 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.967 | 1.000 | **0.983** | 117 |
| en | PER | 1.000 | 1.000 | 1.000 | 29 ⚠︎ |
| en | RRN | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 29 ⚠︎ |
| en | CARD | 1.000 | 1.000 | 1.000 | 27 ⚠︎ |
| en | ORG | 1.000 | 1.000 | 1.000 | 32 |
| **ko** | *all* | 0.932 | 1.000 | **0.965** | 247 |
| ko | PER | 0.984 | 1.000 | 0.992 | 61 |
| ko | RRN | 0.744 | 1.000 | 0.853 | 29 ⚠︎ |
| ko | PHONE | 1.000 | 1.000 | 1.000 | 27 ⚠︎ |
| ko | ADDRESS | 1.000 | 1.000 | 1.000 | 63 |
| ko | CARD | 0.829 | 1.000 | 0.907 | 34 |
| ko | ORG | 1.000 | 1.000 | 1.000 | 33 |
| **code_switched** | *all* | 1.000 | 1.000 | **1.000** | 72 |
| code_switched | PER | 1.000 | 1.000 | 1.000 | 49 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 23 ⚠︎ |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `gen`

**micro-F1 0.8988** · macro-F1 0.8994 · 874 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.833 | 1.000 | **0.909** | 235 |
| en | PER | 1.000 | 1.000 | 1.000 | 59 |
| en | RRN | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 54 |
| en | CARD | 1.000 | 1.000 | 1.000 | 73 |
| en | ORG | 1.000 | 1.000 | 1.000 | 49 |
| **ko** | *all* | 0.830 | 0.953 | **0.887** | 491 |
| ko | PER | 0.833 | 0.833 | 0.833 | 126 |
| ko | RRN | 0.404 | 1.000 | 0.575 | 46 |
| ko | PHONE | 0.982 | 1.000 | 0.991 | 55 |
| ko | ADDRESS | 1.000 | 1.000 | 1.000 | 125 |
| ko | CARD | 0.938 | 1.000 | 0.968 | 61 |
| ko | ORG | 0.974 | 0.974 | 0.974 | 78 |
| **code_switched** | *all* | 0.957 | 0.892 | **0.923** | 148 |
| code_switched | PER | 0.942 | 0.860 | 0.899 | 114 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 34 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `switched`

**micro-F1 0.8451** · macro-F1 0.9002 · 800 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **code_switched** | *all* | 0.878 | 0.815 | **0.845** | 800 |
| code_switched | PER | 0.840 | 0.764 | 0.800 | 627 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 173 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `real`

**micro-F1 0.6927** · macro-F1 0.6717 · 804 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.751 | 0.791 | **0.770** | 411 |
| en | PER | 0.866 | 0.892 | 0.879 | 232 |
| en | ORG | 0.608 | 0.659 | 0.633 | 179 |
| **ko** | *all* | 0.603 | 0.618 | **0.611** | 393 |
| ko | PER | 0.652 | 0.696 | 0.673 | 253 |
| ko | ORG | 0.504 | 0.479 | 0.491 | 140 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

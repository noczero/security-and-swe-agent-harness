# PII tagger — training run

`FacebookAI/xlm-roberta-base`, seed 0 — **evaluation only**, scoring previously trained weights.

## Sets, and what each one is worth

| set | what it measures |
| --- | --- |
| `dev` **(optimistic)** | Same pools and scaffolds as training. Measures memorisation as much as skill. |
| `gen` | Held-out entity pools and held-out scaffolds. Used to choose between configurations, so it is a development set — not an untouched one. |
| `switched` | Built by us; no public EN-KO code-switched NER benchmark exists. |

### All sets, side by side

| set | micro-F1 | macro-F1 | P | R | gold spans |
| --- | ---: | ---: | ---: | ---: | ---: |
| **dev** | **0.8666** | 0.8279 | 0.834 | 0.901 | 436 |
| **gen** | **0.8126** | 0.8180 | 0.772 | 0.858 | 874 |
| **switched** | **0.7202** | 0.8229 | 0.723 | 0.718 | 800 |

F1 per entity type, per set (support in brackets):

| entity | dev | gen | switched |
| --- | ---: | ---: | ---: |
| PER | 0.968 (139) | 0.818 (299) | 0.646 (627) |
| RRN | 0.767 (29)⚠︎ | 0.495 (46) | — |
| PHONE | 0.517 (27)⚠︎ | 0.931 (55) | — |
| EMAIL | 1.000 (52) | 1.000 (88) | 1.000 (173) |
| ADDRESS | 0.921 (63) | 0.960 (125) | — |
| CARD | 0.707 (61) | 0.747 (134) | — |
| ORG | 0.916 (65) | 0.774 (127) | 0.000 (0)⚠︎ |

F1 per language bucket, per set:

| bucket | dev | gen | switched |
| --- | ---: | ---: | ---: |
| en | 0.959 (117) | 0.892 (235) | — |
| ko | 0.794 (247) | 0.794 (491) | — |
| code_switched | 0.972 (72) | 0.735 (148) | 0.720 (800) |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### The DEV-to-GEN gap

DEV micro-F1 0.8666 · GEN micro-F1 0.8126 · **gap +0.0540**.

DEV reuses the training entity pools and the training sentence scaffolds; GEN reuses neither. The gap is therefore a property of the *data*, not of the model: it is how much of the DEV score comes from having seen these exact entities in these exact frames. A small gap means the entities were learned. A large one means the frames were memorised — which is what the pipeline proof's F1 = 1.000 actually measured.

### Leakage, checked rather than promised

GEN shares **0** entity surfaces with our generator's training half. That is asserted in code and the run aborts if it is ever non-zero — it has already caught one real leak, where English organisation names were a module constant rather than a partitioned pool.

## Determinism, measured

Not measured this run (`--skip-determinism`).

## Cost

- Wall clock: **0.2 min** end to end
- Peak MPS driver allocation: **n/a GB**
- Peak process RSS: **1.16 GB**
- CPU inference: 7.43 ms/sentence on `dev`, 6.06 ms/sentence on `gen`, 6.36 ms/sentence on `switched`

## Reproducing this

```bash
uv sync --frozen
uv run --frozen python scripts/train_pii.py
```

Environment recorded in `metrics.json`: torch 2.13.0, transformers 5.14.1, `uv.lock` sha256 `4496d73eb5bcc9b4`.

## Per-set detail

### `dev`

**micro-F1 0.8666** · macro-F1 0.8279 · 436 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.921 | 1.000 | **0.959** | 117 |
| en | PER | 1.000 | 1.000 | 1.000 | 29 ⚠︎ |
| en | RRN | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | PHONE | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 29 ⚠︎ |
| en | CARD | 0.931 | 1.000 | 0.964 | 27 ⚠︎ |
| en | ORG | 1.000 | 1.000 | 1.000 | 32 |
| **ko** | *all* | 0.757 | 0.834 | **0.794** | 247 |
| ko | PER | 0.938 | 0.984 | 0.960 | 61 |
| ko | RRN | 0.852 | 0.793 | 0.821 | 29 ⚠︎ |
| ko | PHONE | 0.397 | 0.852 | 0.541 | 27 ⚠︎ |
| ko | ADDRESS | 0.921 | 0.921 | 0.921 | 63 |
| ko | CARD | 0.538 | 0.412 | 0.467 | 34 |
| ko | ORG | 0.824 | 0.848 | 0.836 | 33 |
| **code_switched** | *all* | 0.972 | 0.972 | **0.972** | 72 |
| code_switched | PER | 0.959 | 0.959 | 0.959 | 49 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 23 ⚠︎ |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `gen`

**micro-F1 0.8126** · macro-F1 0.8180 · 874 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.805 | 1.000 | **0.892** | 235 |
| en | PER | 1.000 | 1.000 | 1.000 | 59 |
| en | RRN | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | PHONE | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 54 |
| en | CARD | 0.760 | 1.000 | 0.864 | 73 |
| en | ORG | 1.000 | 1.000 | 1.000 | 49 |
| **ko** | *all* | 0.762 | 0.829 | **0.794** | 491 |
| ko | PER | 0.893 | 0.857 | 0.874 | 126 |
| ko | RRN | 0.430 | 1.000 | 0.601 | 46 |
| ko | PHONE | 0.900 | 0.982 | 0.939 | 55 |
| ko | ADDRESS | 0.953 | 0.968 | 0.960 | 125 |
| ko | CARD | 0.567 | 0.623 | 0.594 | 61 |
| ko | ORG | 0.769 | 0.513 | 0.615 | 78 |
| **code_switched** | *all* | 0.740 | 0.730 | **0.735** | 148 |
| code_switched | PER | 0.673 | 0.649 | 0.661 | 114 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 34 |
| code_switched | ORG | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `switched`

**micro-F1 0.7202** · macro-F1 0.8229 · 800 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **code_switched** | *all* | 0.723 | 0.718 | **0.720** | 800 |
| code_switched | PER | 0.652 | 0.640 | 0.646 | 627 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 173 |
| code_switched | ORG | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |

⚠︎ fewer than 30 gold instances — rate is not reliable.

# PII tagger — training run

`FacebookAI/xlm-roberta-base`, seed 0, trained on 18424 examples (3 epochs, 3456 steps) in 23.4 min on mps.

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
| **gen** | **0.9286** | 0.9598 | 0.913 | 0.945 | 874 |
| **switched** | **0.7713** | 0.8484 | 0.728 | 0.820 | 800 |
| **real** | **0.7076** | 0.6896 | 0.692 | 0.724 | 804 |

F1 per entity type, per set (support in brackets):

| entity | dev | gen | switched | real |
| --- | ---: | ---: | ---: | ---: |
| PER | 1.000 (120) | 0.842 (299) | 0.717 (627) | 0.793 (485) |
| RRN | 1.000 (33) | 0.979 (46) | — | — |
| PHONE | 1.000 (30) | 1.000 (55) | — | — |
| EMAIL | 1.000 (48) | 1.000 (88) | 0.980 (173) | — |
| ADDRESS | 1.000 (54) | 0.984 (125) | — | 0.000 (0)⚠︎ |
| CARD | 1.000 (74) | 0.975 (134) | — | — |
| ORG | 1.000 (65) | 0.939 (127) | — | 0.587 (319) |

F1 per language bucket, per set:

| bucket | dev | gen | switched | real |
| --- | ---: | ---: | ---: | ---: |
| en | 1.000 (133) | 0.996 (235) | — | 0.769 (411) |
| ko | 1.000 (243) | 0.936 (491) | — | 0.646 (393) |
| code_switched | 1.000 (48) | 0.804 (148) | 0.771 (800) | — |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### The DEV-to-GEN gap

DEV micro-F1 1.0000 · GEN micro-F1 0.9286 · **gap +0.0714**.

DEV reuses the training entity pools and the training sentence scaffolds; GEN reuses neither. The gap is therefore a property of the *data*, not of the model: it is how much of the DEV score comes from having seen these exact entities in these exact frames. A small gap means the entities were learned. A large one means the frames were memorised — which is what the pipeline proof's F1 = 1.000 actually measured.

### Leakage, checked rather than promised

GEN shares **0** entity surfaces with our generator's training half. That is asserted in code and the run aborts if it is ever non-zero — it has already caught one real leak, where English organisation names were a module constant rather than a partitioned pool.

### A caveat on REAL

The public corpora are general NER, not PII, so only `PER` and `ORG` transfer. REAL therefore says nothing about `RRN`, `CARD`, `PHONE`, `EMAIL` or `ADDRESS`, and its micro-F1 is not comparable with the synthetic sets' — it is a different mix of types over naturally-occurring text.

## Determinism, measured

Not measured this run (`--skip-determinism`).

## Cost

- Wall clock: **23.9 min** end to end
- Peak MPS driver allocation: **12.8 GB**
- Peak process RSS: **2.02 GB**
- CPU inference: 4.87 ms/sentence on `dev`, 4.6 ms/sentence on `gen`, 4.87 ms/sentence on `switched`, 16.64 ms/sentence on `real`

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

**micro-F1 0.9286** · macro-F1 0.9598 · 874 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.992 | 1.000 | **0.996** | 235 |
| en | PER | 1.000 | 1.000 | 1.000 | 59 |
| en | RRN | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 54 |
| en | CARD | 1.000 | 1.000 | 1.000 | 73 |
| en | ORG | 1.000 | 1.000 | 1.000 | 49 |
| **ko** | *all* | 0.923 | 0.949 | **0.936** | 491 |
| ko | PER | 0.814 | 0.905 | 0.857 | 126 |
| ko | RRN | 1.000 | 1.000 | 1.000 | 46 |
| ko | PHONE | 1.000 | 1.000 | 1.000 | 55 |
| ko | ADDRESS | 0.984 | 0.984 | 0.984 | 125 |
| ko | CARD | 0.897 | 1.000 | 0.946 | 61 |
| ko | ORG | 0.944 | 0.859 | 0.899 | 78 |
| **code_switched** | *all* | 0.767 | 0.845 | **0.804** | 148 |
| code_switched | PER | 0.705 | 0.798 | 0.749 | 114 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 34 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `switched`

**micro-F1 0.7713** · macro-F1 0.8484 · 800 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **code_switched** | *all* | 0.728 | 0.820 | **0.771** | 800 |
| code_switched | PER | 0.670 | 0.770 | 0.717 | 627 |
| code_switched | EMAIL | 0.961 | 1.000 | 0.980 | 173 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `real`

**micro-F1 0.7076** · macro-F1 0.6896 · 804 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.772 | 0.766 | **0.769** | 411 |
| en | PER | 0.902 | 0.871 | 0.886 | 232 |
| en | ORG | 0.614 | 0.631 | 0.623 | 179 |
| **ko** | *all* | 0.617 | 0.679 | **0.646** | 393 |
| ko | PER | 0.700 | 0.719 | 0.710 | 253 |
| ko | ADDRESS | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| ko | ORG | 0.494 | 0.607 | 0.545 | 140 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

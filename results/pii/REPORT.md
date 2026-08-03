# PII tagger — training run

`FacebookAI/xlm-roberta-base`, seed 0, trained on 23651 examples (3 epochs, 4437 steps) in 27.2 min on mps.

## Sets, and what each one is worth

| set | what it measures |
| --- | --- |
| `dev` **(optimistic)** | Same pools and scaffolds as training. Measures memorisation as much as skill. |
| `gen` | Held-out entity pools and held-out scaffolds; nothing here was seen in training. |
| `switched` | Built by us; no public EN-KO code-switched NER benchmark exists. |
| `real` | Public corpus rows quarantined from training; manifest records 912 held-out indices. |

### All sets, side by side

| set | micro-F1 | macro-F1 | P | R | gold spans |
| --- | ---: | ---: | ---: | ---: | ---: |
| **dev** | **1.0000** | 1.0000 | 1.000 | 1.000 | 648 |
| **gen** | **0.7947** | 0.7219 | 0.796 | 0.794 | 863 |
| **switched** | **0.7918** | 0.8588 | 0.869 | 0.728 | 1200 |
| **real** | **0.7142** | 0.7073 | 0.739 | 0.691 | 1701 |

F1 per entity type, per set (support in brackets):

| entity | dev | gen | switched | real |
| --- | ---: | ---: | ---: | ---: |
| PER | 1.000 (203) | 0.884 (290) | 0.718 (909) | 0.766 (969) |
| RRN | 1.000 (52) | 0.244 (61) | — | — |
| PHONE | 1.000 (52) | 0.570 (55) | — | — |
| EMAIL | 1.000 (71) | 1.000 (101) | 1.000 (291) | — |
| ADDRESS | 1.000 (89) | 0.748 (126) | — | — |
| CARD | 1.000 (88) | 0.731 (109) | — | — |
| ORG | 1.000 (93) | 0.876 (121) | 0.000 (0)⚠︎ | 0.648 (732) |

F1 per language bucket, per set:

| bucket | dev | gen | switched | real |
| --- | ---: | ---: | ---: | ---: |
| en | 1.000 (185) | 1.000 (260) | — | 0.769 (811) |
| ko | 1.000 (367) | 0.686 (477) | — | 0.661 (890) |
| code_switched | 1.000 (96) | 0.793 (126) | 0.792 (1200) | — |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### The DEV-to-GEN gap

DEV micro-F1 1.0000 · GEN micro-F1 0.7947 · **gap +0.2053**.

DEV reuses the training entity pools and the training sentence scaffolds; GEN reuses neither. The gap is therefore a property of the *data*, not of the model: it is how much of the DEV score comes from having seen these exact entities in these exact frames. A small gap means the entities were learned. A large one means the frames were memorised — which is what the pipeline proof's F1 = 1.000 actually measured.

### Leakage, checked rather than promised

GEN shares **0** entity surfaces with our generator's training half. That is asserted in code and the run aborts if it is ever non-zero — it has already caught one real leak, where English organisation names were a module constant rather than a partitioned pool.

GEN does share **3** name(s) with the public corpus rows: `이지은`, `조민아`, `한지은`. These are not a partition failure — they are real Korean names our generator independently produced, because given names come from a small inventory. They are reported rather than removed: deleting them would strip exactly the most common names from the held-out set and bias it in the model's favour.

### A caveat on REAL

The public corpora are general NER, not PII, so only `PER` and `ORG` transfer. REAL therefore says nothing about `RRN`, `CARD`, `PHONE`, `EMAIL` or `ADDRESS`, and its micro-F1 is not comparable with the synthetic sets' — it is a different mix of types over naturally-occurring text.

## Determinism, measured

**Training on `mps` is not reproducible; on CPU it is.** Two runs from seed 0, identical data in identical order, diverge by up to `9.96e-05` per parameter after 12 steps on `mps`, and by exactly 0 on CPU. The seeding is therefore correct and the nondeterminism is the backend's.

The consequence is concrete: a number in this report cannot be reproduced to the last decimal by re-running the command, only to within run-to-run variation. Anyone quoting it should treat the trailing digits as noise. Forward passes *are* bitwise identical, so inference — the thing that ships — is reproducible.

- **forward_eval_device** — `{"device": "cpu", "repeats": 5, "max_logit_delta": 0.0, "predicted_labels_identical": true, "bitwise_identical": true}`
- **forward_train_device** — `{"device": "mps", "repeats": 5, "max_logit_delta": 0.0, "predicted_labels_identical": true, "bitwise_identical": true}`
- **training** — `{"device": "mps", "steps": 12, "seed": 0, "final_losses": [1.386038899421692, 1.3861994743347168], "max_parameter_delta": 9.959936141967773e-05, "weights_identical": false}`
- **training_cpu_control** — `{"device": "cpu", "steps": 12, "seed": 0, "final_losses": [1.4231352806091309, 1.4231352806091309], "max_parameter_delta": 0.0, "weights_identical": true}`

Pinned seeds are a claim about our code. These numbers are a claim about the backend underneath it, which is why they are measured rather than asserted.

## Cost

- Wall clock: **28.3 min** end to end
- Peak MPS driver allocation: **11.91 GB**
- Peak process RSS: **7.79 GB**
- CPU inference: 5.29 ms/sentence on `dev`, 4.96 ms/sentence on `gen`, 5.16 ms/sentence on `switched`, 18.4 ms/sentence on `real`

## Reproducing this

```bash
uv sync --frozen
uv run --frozen python scripts/train_pii.py
```

Environment recorded in `metrics.json`: torch 2.13.0, transformers 5.14.1, `uv.lock` sha256 `720938105dfdc6a3`.

## Per-set detail

### `dev`

**micro-F1 1.0000** · macro-F1 1.0000 · 648 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 1.000 | 1.000 | **1.000** | 185 |
| en | PER | 1.000 | 1.000 | 1.000 | 47 |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 45 |
| en | CARD | 1.000 | 1.000 | 1.000 | 47 |
| en | ORG | 1.000 | 1.000 | 1.000 | 46 |
| **ko** | *all* | 1.000 | 1.000 | **1.000** | 367 |
| ko | PER | 1.000 | 1.000 | 1.000 | 86 |
| ko | RRN | 1.000 | 1.000 | 1.000 | 52 |
| ko | PHONE | 1.000 | 1.000 | 1.000 | 52 |
| ko | ADDRESS | 1.000 | 1.000 | 1.000 | 89 |
| ko | CARD | 1.000 | 1.000 | 1.000 | 41 |
| ko | ORG | 1.000 | 1.000 | 1.000 | 47 |
| **code_switched** | *all* | 1.000 | 1.000 | **1.000** | 96 |
| code_switched | PER | 1.000 | 1.000 | 1.000 | 70 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 26 ⚠︎ |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `gen`

**micro-F1 0.7947** · macro-F1 0.7219 · 863 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 1.000 | 1.000 | **1.000** | 260 |
| en | PER | 1.000 | 1.000 | 1.000 | 70 |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 71 |
| en | CARD | 1.000 | 1.000 | 1.000 | 58 |
| en | ORG | 1.000 | 1.000 | 1.000 | 61 |
| **ko** | *all* | 0.670 | 0.702 | **0.686** | 477 |
| ko | PER | 0.883 | 0.976 | 0.927 | 124 |
| ko | RRN | 0.476 | 0.164 | 0.244 | 61 |
| ko | PHONE | 0.399 | 1.000 | 0.570 | 55 |
| ko | ADDRESS | 0.721 | 0.778 | 0.748 | 126 |
| ko | CARD | 0.750 | 0.118 | 0.203 | 51 |
| ko | ORG | 0.750 | 0.750 | 0.750 | 60 |
| **code_switched** | *all* | 0.891 | 0.714 | **0.793** | 126 |
| code_switched | PER | 0.845 | 0.625 | 0.719 | 96 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 30 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `switched`

**micro-F1 0.7918** · macro-F1 0.8588 · 1200 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **code_switched** | *all* | 0.869 | 0.728 | **0.792** | 1200 |
| code_switched | PER | 0.816 | 0.640 | 0.718 | 909 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 291 |
| code_switched | ORG | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `real`

**micro-F1 0.7142** · macro-F1 0.7073 · 1701 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.768 | 0.769 | **0.769** | 811 |
| en | PER | 0.885 | 0.856 | 0.870 | 403 |
| en | ORG | 0.661 | 0.684 | 0.672 | 408 |
| **ko** | *all* | 0.708 | 0.620 | **0.661** | 890 |
| ko | PER | 0.748 | 0.636 | 0.688 | 566 |
| ko | ORG | 0.642 | 0.593 | 0.616 | 324 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

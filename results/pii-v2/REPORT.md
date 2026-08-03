# PII tagger — training run

`FacebookAI/xlm-roberta-base`, seed 0, trained on 33953 examples (3 epochs, 6369 steps) in 43.3 min on mps.

## Sets, and what each one is worth

| set | what it measures |
| --- | --- |
| `dev` **(optimistic)** | Same pools and scaffolds as training. Measures memorisation as much as skill. |
| `gen` | Held-out entity pools and held-out scaffolds. Used to choose between configurations, so it is a development set — not an untouched one. |
| `switched` | Built by us; no public EN-KO code-switched NER benchmark exists. |
| `real` | Public corpus rows quarantined from training; manifest records 912 held-out indices. |
| `test` | A third pool partition and a third scaffold group, disjoint from both training and GEN. Scored once, at the end; nothing was tuned against it. |

### All sets, side by side

| set | micro-F1 | macro-F1 | P | R | gold spans |
| --- | ---: | ---: | ---: | ---: | ---: |
| **dev** | **1.0000** | 1.0000 | 1.000 | 1.000 | 642 |
| **gen** | **0.9711** | 0.9818 | 0.963 | 0.979 | 874 |
| **switched** | **0.9161** | 0.9461 | 0.896 | 0.938 | 1200 |
| **real** | **0.7356** | 0.7247 | 0.713 | 0.760 | 1701 |
| **test** | **0.9804** | 0.9875 | 0.980 | 0.980 | 866 |

F1 per entity type, per set (support in brackets):

| entity | dev | gen | switched | real | test |
| --- | ---: | ---: | ---: | ---: | ---: |
| PER | 1.000 (196) | 0.924 (299) | 0.892 (927) | 0.806 (969) | 0.962 (284) |
| RRN | 1.000 (47) | 0.948 (46) | — | — | 1.000 (57) |
| PHONE | 1.000 (43) | 1.000 (55) | — | — | 1.000 (66) |
| EMAIL | 1.000 (71) | 1.000 (88) | 1.000 (273) | — | 1.000 (90) |
| ADDRESS | 1.000 (80) | 1.000 (125) | — | — | 1.000 (122) |
| CARD | 1.000 (104) | 1.000 (134) | — | 0.000 (0)⚠︎ | 1.000 (122) |
| ORG | 1.000 (101) | 1.000 (127) | — | 0.643 (732) | 0.951 (125) |

F1 per language bucket, per set:

| bucket | dev | gen | switched | real | test |
| --- | ---: | ---: | ---: | ---: | ---: |
| en | 1.000 (194) | 1.000 (235) | — | 0.767 (811) | 1.000 (244) |
| ko | 1.000 (364) | 0.965 (491) | — | 0.707 (890) | 0.969 (490) |
| code_switched | 1.000 (84) | 0.946 (148) | 0.916 (1200) | — | 0.985 (132) |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### The DEV-to-GEN gap

DEV micro-F1 1.0000 · GEN micro-F1 0.9711 · **gap +0.0289**.

DEV reuses the training entity pools and the training sentence scaffolds; GEN reuses neither. The gap is therefore a property of the *data*, not of the model: it is how much of the DEV score comes from having seen these exact entities in these exact frames. A small gap means the entities were learned. A large one means the frames were memorised — which is what the pipeline proof's F1 = 1.000 actually measured.

### Leakage, checked rather than promised

GEN shares **0** entity surfaces with our generator's training half. That is asserted in code and the run aborts if it is ever non-zero — it has already caught one real leak, where English organisation names were a module constant rather than a partitioned pool.

GEN does share **1** name(s) with the public corpus rows: `이지은`. These are not a partition failure — they are real Korean names our generator independently produced, because given names come from a small inventory. They are reported rather than removed: deleting them would strip exactly the most common names from the held-out set and bias it in the model's favour.

### A caveat on REAL

The public corpora are general NER, not PII, so only `PER` and `ORG` transfer. REAL therefore says nothing about `RRN`, `CARD`, `PHONE`, `EMAIL` or `ADDRESS`, and its micro-F1 is not comparable with the synthetic sets' — it is a different mix of types over naturally-occurring text.

## Determinism, measured

**Training on `mps` is not reproducible; on CPU it is.** Two runs from seed 0, identical data in identical order, diverge by up to `1.04e-04` per parameter after 12 steps on `mps`, and by exactly 0 on CPU. The seeding is therefore correct and the nondeterminism is the backend's.

The consequence is concrete: a number in this report cannot be reproduced to the last decimal by re-running the command, only to within run-to-run variation. Anyone quoting it should treat the trailing digits as noise. Forward passes *are* bitwise identical, so inference — the thing that ships — is reproducible.

- **forward_eval_device** — `{"device": "cpu", "repeats": 5, "max_logit_delta": 0.0, "predicted_labels_identical": true, "bitwise_identical": true}`
- **forward_train_device** — `{"device": "mps", "repeats": 5, "max_logit_delta": 0.0, "predicted_labels_identical": true, "bitwise_identical": true}`
- **training** — `{"device": "mps", "steps": 12, "seed": 0, "final_losses": [1.4063626527786255, 1.4063987731933594], "max_parameter_delta": 0.0001036524772644043, "weights_identical": false}`
- **training_cpu_control** — `{"device": "cpu", "steps": 12, "seed": 0, "final_losses": [1.4296168088912964, 1.4296168088912964], "max_parameter_delta": 0.0, "weights_identical": true}`

Pinned seeds are a claim about our code. These numbers are a claim about the backend underneath it, which is why they are measured rather than asserted.

## Cost

- Wall clock: **44.5 min** end to end
- Peak MPS driver allocation: **None GB**
- Peak process RSS: **8.0 GB**
- CPU inference: 5.04 ms/sentence on `dev`, 4.63 ms/sentence on `gen`, 4.9 ms/sentence on `switched`, 18.11 ms/sentence on `real`, 4.56 ms/sentence on `test`

## Reproducing this

```bash
uv sync --frozen
uv run --frozen python scripts/train_pii.py
```

Environment recorded in `metrics.json`: torch 2.13.0, transformers 5.14.1, `uv.lock` sha256 `4496d73eb5bcc9b4`.

## Per-set detail

### `dev`

**micro-F1 1.0000** · macro-F1 1.0000 · 642 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 1.000 | 1.000 | **1.000** | 194 |
| en | PER | 1.000 | 1.000 | 1.000 | 47 |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 45 |
| en | CARD | 1.000 | 1.000 | 1.000 | 49 |
| en | ORG | 1.000 | 1.000 | 1.000 | 53 |
| **ko** | *all* | 1.000 | 1.000 | **1.000** | 364 |
| ko | PER | 1.000 | 1.000 | 1.000 | 91 |
| ko | RRN | 1.000 | 1.000 | 1.000 | 47 |
| ko | PHONE | 1.000 | 1.000 | 1.000 | 43 |
| ko | ADDRESS | 1.000 | 1.000 | 1.000 | 80 |
| ko | CARD | 1.000 | 1.000 | 1.000 | 55 |
| ko | ORG | 1.000 | 1.000 | 1.000 | 48 |
| **code_switched** | *all* | 1.000 | 1.000 | **1.000** | 84 |
| code_switched | PER | 1.000 | 1.000 | 1.000 | 58 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 26 ⚠︎ |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `gen`

**micro-F1 0.9711** · macro-F1 0.9818 · 874 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 1.000 | 1.000 | **1.000** | 235 |
| en | PER | 1.000 | 1.000 | 1.000 | 59 |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 54 |
| en | CARD | 1.000 | 1.000 | 1.000 | 73 |
| en | ORG | 1.000 | 1.000 | 1.000 | 49 |
| **ko** | *all* | 0.952 | 0.978 | **0.965** | 491 |
| ko | PER | 0.858 | 0.913 | 0.885 | 126 |
| ko | RRN | 0.902 | 1.000 | 0.948 | 46 |
| ko | PHONE | 1.000 | 1.000 | 1.000 | 55 |
| ko | ADDRESS | 1.000 | 1.000 | 1.000 | 125 |
| ko | CARD | 1.000 | 1.000 | 1.000 | 61 |
| ko | ORG | 1.000 | 1.000 | 1.000 | 78 |
| **code_switched** | *all* | 0.940 | 0.953 | **0.946** | 148 |
| code_switched | PER | 0.922 | 0.939 | 0.930 | 114 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 34 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `switched`

**micro-F1 0.9161** · macro-F1 0.9461 · 1200 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **code_switched** | *all* | 0.896 | 0.938 | **0.916** | 1200 |
| code_switched | PER | 0.867 | 0.919 | 0.892 | 927 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 273 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `real`

**micro-F1 0.7356** · macro-F1 0.7247 · 1701 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 0.750 | 0.785 | **0.767** | 811 |
| en | PER | 0.845 | 0.903 | 0.873 | 403 |
| en | CARD | 0.000 | 0.000 | 0.000 | 0 ⚠︎ |
| en | ORG | 0.655 | 0.669 | 0.662 | 408 |
| **ko** | *all* | 0.680 | 0.736 | **0.707** | 890 |
| ko | PER | 0.741 | 0.777 | 0.759 | 566 |
| ko | ORG | 0.583 | 0.664 | 0.620 | 324 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

### `test`

**micro-F1 0.9804** · macro-F1 0.9875 · 866 gold spans

| bucket | entity | P | R | F1 | support |
| --- | --- | ---: | ---: | ---: | ---: |
| **en** | *all* | 1.000 | 1.000 | **1.000** | 244 |
| en | PER | 1.000 | 1.000 | 1.000 | 66 |
| en | EMAIL | 1.000 | 1.000 | 1.000 | 57 |
| en | CARD | 1.000 | 1.000 | 1.000 | 56 |
| en | ORG | 1.000 | 1.000 | 1.000 | 65 |
| **ko** | *all* | 0.971 | 0.967 | **0.969** | 490 |
| ko | PER | 0.917 | 0.933 | 0.925 | 119 |
| ko | RRN | 1.000 | 1.000 | 1.000 | 57 |
| ko | PHONE | 1.000 | 1.000 | 1.000 | 66 |
| ko | ADDRESS | 1.000 | 1.000 | 1.000 | 122 |
| ko | CARD | 1.000 | 1.000 | 1.000 | 66 |
| ko | ORG | 0.929 | 0.867 | 0.897 | 60 |
| **code_switched** | *all* | 0.978 | 0.992 | **0.985** | 132 |
| code_switched | PER | 0.970 | 0.990 | 0.980 | 99 |
| code_switched | EMAIL | 1.000 | 1.000 | 1.000 | 33 |

⚠︎ fewer than 30 gold instances — rate is not reliable.

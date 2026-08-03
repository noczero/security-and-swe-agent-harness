# Configuration comparison

Every run below was scored on **identical** evaluation sets — verified by fingerprint, not assumed:

| set | examples | sha256 |
| --- | ---: | --- |
| `gen` | 920 | `1241ade3fafca449` |
| `switched` | 400 | `10e715cf17677f2a` |
| `real` | 452 | `aae04dcf5185bf4f` |

`dev` is excluded: it is built from whichever scaffolds each run trained on, so it is a different set per configuration — meaningful within a run, misleading across them.

## Micro-F1

| set | `A-shipped-2-frames-rescored` | `B-widened-6-frames-rescored` | `C-widened-plus-negatives-rescored` |
| --- | ---: | ---: | ---: |
| **gen** | 0.8227 | 0.8988 | 0.9511 |
| **switched** | 0.6230 | 0.8451 | 0.9370 |
| **real** | 0.6873 | 0.6927 | 0.6272 |

## `gen` — F1 per entity type

| entity | `A-shipped-2-frames-rescored` | `B-widened-6-frames-rescored` | `C-widened-plus-negatives-rescored` |
| --- | ---: | ---: | ---: |
| PER | 0.734 | 0.891 | 0.914 |
| RRN | 0.453 | 0.444 | 1.000 |
| PHONE | 0.935 | 0.991 | 1.000 |
| EMAIL | 1.000 | 1.000 | 1.000 |
| ADDRESS | 1.000 | 1.000 | 1.000 |
| CARD | 0.975 | 0.985 | 0.996 |
| ORG | 0.811 | 0.984 | 0.882 |

### `gen` — precision and recall, where they disagree

| entity | `A-shipped-2-frames-rescored` P / R | `B-widened-6-frames-rescored` P / R | `C-widened-plus-negatives-rescored` P / R |
| --- | ---: | ---: | ---: |
| RRN | 0.293 / 1.000 | 0.286 / 1.000 | 1.000 / 1.000 |
| ORG | 0.740 / 0.898 | 0.984 / 0.984 | 0.789 / 1.000 |

## `switched` — F1 per entity type

| entity | `A-shipped-2-frames-rescored` | `B-widened-6-frames-rescored` | `C-widened-plus-negatives-rescored` |
| --- | ---: | ---: | ---: |
| PER | 0.520 | 0.800 | 0.919 |
| EMAIL | 1.000 | 1.000 | 1.000 |
| ORG | 0.000 | — | — |

### `switched` — precision and recall, where they disagree

| entity | `A-shipped-2-frames-rescored` P / R | `B-widened-6-frames-rescored` P / R | `C-widened-plus-negatives-rescored` P / R |
| --- | ---: | ---: | ---: |

## `real` — F1 per entity type

| entity | `A-shipped-2-frames-rescored` | `B-widened-6-frames-rescored` | `C-widened-plus-negatives-rescored` |
| --- | ---: | ---: | ---: |
| PER | 0.778 | 0.771 | 0.707 |
| ORG | 0.562 | 0.573 | 0.525 |

### `real` — precision and recall, where they disagree

| entity | `A-shipped-2-frames-rescored` P / R | `B-widened-6-frames-rescored` P / R | `C-widened-plus-negatives-rescored` P / R |
| --- | ---: | ---: | ---: |
| PER | 0.843 / 0.722 | 0.752 / 0.790 | 0.677 / 0.740 |
| ORG | 0.551 / 0.574 | 0.566 / 0.580 | 0.439 / 0.652 |

## Configurations

| run | train scaffolds | negatives in training | widened name pools |
| --- | --- | ---: | --- |
| `A-shipped-2-frames-rescored` | [0, 1, 2, 3, 4, 5] | 0 | False |
| `B-widened-6-frames-rescored` | [0, 1, 2, 3, 4, 5] | 0 | False |
| `C-widened-plus-negatives-rescored` | [0, 1, 2, 3, 4, 5] | 0 | False |
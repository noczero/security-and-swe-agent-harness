# Optimising the tagger: what changed the number, and what did not

There are seven training configurations. Each one has one change from the
configuration before it, and we scored all of them on **identical** evaluation
sets. [`COMPARISON.md`](COMPARISON.md) gives the automatic tables for each type.

## Result

| | gen | switched | real |
| --- | ---: | ---: | ---: |
| **A** shipped frames (control) | 0.8227 | 0.6230 | 0.6873 |
| **B** + more sentence frames | 0.8988 | 0.8451 | 0.6927 |
| **C** + numeric negatives | 0.9511 | 0.9370 | 0.6272 |
| **D** + larger Korean name pools | 0.9471 | **0.9687** | 0.5953 |
| **E** + real text ×3 | 0.9622 | 0.9381 | 0.7015 |
| **F** + prose negatives | 0.9286 | 0.7713 | **0.7076** |
| **G** real text ×6 | **0.9687** | **0.9745** | 0.7029 |
| **G** again, same seed | 0.9863 | 0.9379 | **0.7246** |

> **Read that last row before you read the rest of the table.** It is G, run again
> with an identical configuration and an identical seed. It is different from G by
> 0.018 on GEN and by 0.037 on SWITCHED. Training on MPS is not reproducible, so
> this is the noise floor. And it is larger than most of the differences above. See
> [below](#where-it-stopped-and-what-the-error-bar-did-to-these-conclusions).

## Three things had to be true before any of this had a meaning

**GEN could no longer be the headline.** We used it to diagnose the cue-word
failure, and this makes it a development set from that time. To tune against it and
then report it is the same self-deception that the DEV set exists to show. So we
divided the pools and the scaffolds three ways, and we put TEST behind an explicit
flag.

**We had to run the control again. We could not use the number that we remembered.**
A comparison of a new configuration against the earlier reported 0.7947 confounds
the change with a different data regime. We keep the scaffold indices 0–1 exactly so
that we can train the shipped configuration again and score it on the same frames.

**The evaluation could not measure precision at all.** Each sentence that the
generator made contained an entity. So no model could ever be charged for a
detection on a number that it must ignore. Now 15% of each evaluation set is digits
with no PII, and this makes the earlier reported 0.7947 a little optimistic.

## What changed the number

### A view of what is *not* an identifier was better than a view of more identifiers

The diagnosis was that the model had learned "the number after 주민등록번호" instead
of the shape of an RRN. It gave the label PHONE to 40 of the 61 held-out RRNs.

The obvious correction was more sentence frames. This includes frames with no type
cue at all, shared word for word across RRN, PHONE and CARD, so that only the
structure of the value can give a label. **This correction did nothing for RRN**:
0.453 → 0.444.

The correction that operated was negatives: sentences with digits and no PII, with a
shape that is confusable. Order numbers deliberately have the shape of an RRN, and
postcodes are deliberately near to an address. Nothing has the shape of a card,
because a negative that is valid under Luhn teaches the model to miss a real card.
RRN went to **1.000 precision and 1.000 recall**.

The added frames were not a waste. They took PER from 0.734 to 0.891, and SWITCHED
from 0.623 to 0.845. But the type that was truly broken needed the opposite kind of
example from the example that it did not have.

### Synthetic variety makes the result worse without real text to hold it

**D is the most useful failure here.** Larger Korean name pools improved each
synthetic set, because training saw only 8 given-name syllables after the three-way
split. But they pushed REAL to **0.5953**, its worst value anywhere, and below the
start configuration that we did not change.

E changes nothing except the volume of real text. It recovers REAL to 0.7015, the
best value of any configuration, and it also takes GEN to its best value. The two
were never in conflict. They only looked like a conflict while the real text became
weaker.

## What did not work

**Prose negatives (F).** We built them to correct the remaining weakness of C. Its
false ORG positives were not spread thin. They were concentrated: 34 instances of
one word, 교육 ("education"), in a held-out frame where an entity usually sits. The
numeric negatives teach nothing about an unfamiliar *word*, so we added prose
negatives with no PII and no digits.

But when we tested them, E had already corrected the problem in a different way. A
real corpus sentence teaches what an ordinary noun looks like better than twenty
synthetic templates do. The ORG score of E recovered to 0.965 with no prose
negatives at all. On top of E, the prose negatives cost **0.034 on GEN and 0.166 on
SWITCHED**. We keep them in the codebase, off by default, and we record the negative
result.

## Two ways in which the measurement was wrong before it was right

**A comparison of A against B became invalid with no message.** We put two runs in a
queue, one after the other, and we edited the generator between them. The first had
already imported the old module and evaluated on 800 sentences. The second evaluated
on 920. Nothing in either output said this. `metrics.json` now records a sha256 and
a count for each evaluation split, and `compare_pii_runs.py` refuses to build a
table if they do not match.

**A REAL score of 0.8176 was memorisation.** We scored the first shipped model again
on the new sets, and its REAL score was far above each experiment and above its own
reported 0.7142. `quarantine()` shuffles the list that it receives, and
`--corpus-limit` 2000 and 4000 build *different* lists. So their held-out slices are
not nested: **375 of the 452 REAL rows — 83% — were in the training data of that
model.** The training now writes its corpus limit next to the weights, and
`--eval-only` refuses to run if the limits do not match.

No test found these two problems. A number that looked too good found both, and then
a check confirmed them.

## Where it stopped, and what the error bar did to these conclusions

The gain for each round on GEN looked like a clean convergence: **+0.076, +0.052,
+0.011 and +0.0065**. To declare a plateau on a difference of 0.0065 needs an error
bar, and not an assertion. So **we ran G a second time, with an identical
configuration and an identical seed.** Training on MPS is not reproducible, so the
difference between those two runs is only non-determinism in the backend.

| set | G | G again | difference |
| --- | ---: | ---: | ---: |
| gen | 0.9687 | 0.9863 | **0.0176** |
| switched | 0.9745 | 0.9379 | **0.0366** |
| real | 0.7029 | 0.7246 | **0.0217** |

**The run-to-run range is larger than most of the improvements in this table.** This
is a new read of the seven configurations against it:

| comparison | GEN | outside the noise? |
| --- | ---: | --- |
| A → B (more frames) | +0.076 | **yes**, by about 4× |
| B → C (negatives) | +0.052 | **yes**, by about 3× |
| C → D → E → G | +0.011, +0.015, +0.0065 | **no**. All inside |
| C → F (prose negatives) | −0.022 | at the limit |

SWITCHED has the same shape. A → B (+0.222) and B → C (+0.092) are real, and the
−0.166 of F is real. Everything else is inside ±0.037.

### The uncomfortable part: REAL never moved

| A | B | C | D | E | F | G | G again |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6873 | 0.6927 | 0.6272 | 0.5953 | 0.7015 | 0.7076 | 0.7029 | 0.7246 |

C and D are true regressions: 0.060 and 0.092 below the start point, which is
several times the range. Each configuration from E onward is between 0.70 and 0.72,
against a start configuration of 0.6873. **This net gain of about 0.02–0.04 is at
the noise floor, or barely above it.**

So this is the honest summary of the full exercise:

- **There are large and real gains on the held-out sets of our own generator.** GEN
  is +0.13 and SWITCHED is +0.31, from A to the final configuration. Both are far
  outside the noise, and two changes give both: more sentence frames, and negatives.
- **There is no gain on real text that we can show.** The later configurations used
  their effort to recover the ground that C and D lost, and they finished at about
  the point where the untouched configuration started.

This is a finding about the data. It is the same finding that the dev-to-gen gap
made at the start, one level higher: **an improvement to a synthetic generator
mostly gives performance on that synthetic generator.** REAL is the only signal here
about true text, it covers only two of the seven types, and it did not move.

### How much to trust the error bar

It comes from **one pair of runs**. This is enough to show that the range is not
negligible, and that we cannot resolve a difference of 0.01. That is what we use it
for. But it is not a distribution. A true confidence interval needs several runs for
each configuration, and we did not do this. Each number in this document is one run.

## Which configuration we shipped

We shipped **E**: more frames, numeric negatives, larger training name pools and
real text ×3, trained at full scale.

G scored a little higher. But we cannot tell E and G apart at this noise level, and
G takes two times the training time. Where you cannot tell two options apart, the
cheaper option is the correct answer.

One component of E is **not individually shown**: the larger Korean name pools.
Alone (C → D), they were inside the noise on GEN and they *made REAL worse*. We keep
them because training otherwise sees only 8 given-name syllables, and the data card
already names this as the largest known gap in the dataset. So they correct a
recorded weakness, although this experiment could not show their value. This is a
judgement. We mark it as such, and we do not present it as a result.

We do **not** include the prose negatives (F). Their regression on SWITCHED was well
outside the noise.

## The honest limits of this exercise

- **Each number here is one run** at a reduced scale (10,000 synthetic examples
  instead of 20,000). We selected this scale so that a comparison of seven
  configurations fits in an afternoon. We selected the configuration at that scale,
  and the final model trained at full scale. This assumes that the order stays the
  same, and we did not verify it.
- **GEN is now a development set.** We read it many times and selected against it.
  Its numbers are optimistic by construction. TEST exists for this reason, with the
  warnings in [`TEST-SET-DISCLOSURE.md`](TEST-SET-DISCLOSURE.md).
- **REAL covers only PER and ORG.** So five of the seven types have no real-text
  evidence at all, and the types that improved most are exactly the types with no
  evidence.

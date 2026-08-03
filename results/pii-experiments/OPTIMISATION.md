# Optimising the tagger: what moved the number, and what did not

Seven training configurations, each differing from its predecessor by one thing,
all scored on **identical** evaluation sets. Auto-generated per-type tables:
[`COMPARISON.md`](COMPARISON.md).

## Result

| | gen | switched | real |
| --- | ---: | ---: | ---: |
| **A** shipped frames (control) | 0.8227 | 0.6230 | 0.6873 |
| **B** + widened sentence frames | 0.8988 | 0.8451 | 0.6927 |
| **C** + numeric negatives | 0.9511 | 0.9370 | 0.6272 |
| **D** + widened Korean name pools | 0.9471 | **0.9687** | 0.5953 |
| **E** + real text ×3 | 0.9622 | 0.9381 | 0.7015 |
| **F** + prose negatives | 0.9286 | 0.7713 | **0.7076** |
| **G** real text ×6 | **0.9687** | **0.9745** | 0.7029 |
| **G** again, same seed | 0.9863 | 0.9379 | **0.7246** |

> **Read that last row before the rest of the table.** It is G re-run with an
> identical configuration and an identical seed, and it differs from G by 0.018
> on GEN and 0.037 on SWITCHED. Training on MPS is not reproducible, so that is
> the noise floor — and it is larger than most of the differences above. See
> [below](#where-it-stopped-and-what-the-error-bar-did-to-these-conclusions).

## Three things had to be true before any of this meant anything

**GEN could no longer be the headline.** It was used to diagnose the cue-word
failure, which makes it a development set from that moment. Tuning against it and
then reporting it is the same self-deception the DEV set exists to expose, so
pools and scaffolds were split three ways and TEST put behind an explicit flag.

**The control had to be re-run, not remembered.** Comparing a new configuration
against the previously reported 0.7947 would confound the change with a different
data regime. Scaffold indices 0–1 are kept precisely so the shipped configuration
can be trained again and scored on the same frames.

**The evaluation could not measure precision at all.** Every sentence the
generator made contained an entity, so no model could ever be charged for firing
on a number it should have ignored. 15% of every evaluation set is now
digits-with-no-PII, which makes the previously reported 0.7947 slightly
optimistic in retrospect.

## What actually moved the number

### Being shown what is *not* an identifier beat being shown more identifiers

The diagnosis was that the model had learned "the number after 주민등록번호"
rather than the RRN's shape — 40 of 61 held-out RRNs came back labelled PHONE.

The obvious fix was more sentence frames, including frames carrying no type cue
at all, shared verbatim across RRN, PHONE and CARD so that only the value's
structure could assign a label. **That fix did nothing for RRN**: 0.453 → 0.444.

What worked was negatives — sentences with digits and no PII, shaped to be
confusable (order numbers deliberately RRN-shaped, postcodes deliberately
address-adjacent, nothing card-shaped because a Luhn-valid negative would teach
the model to miss real cards). RRN went to **1.000 precision, 1.000 recall**.

The widened frames were not wasted; they carried PER from 0.734 to 0.891 and
SWITCHED from 0.623 to 0.845. But the type that was actually broken needed the
opposite kind of example from the one it was missing.

### Synthetic diversity backfires without real text to anchor it

**D is the most useful failure here.** Widening the Korean name pools — training
saw only 8 given-name syllables after the three-way split — improved every
synthetic set and pushed REAL to **0.5953**, its worst value anywhere, below the
unmodified starting configuration.

E changes nothing except real-text volume and recovers REAL to 0.7015, the best
of any configuration, while also taking GEN to its best value. The two were never
in tension; they only looked that way while real text was being diluted.

## What did not work

**Prose negatives (F).** Built to fix C's remaining weakness: its ORG false
positives were not spread thin but concentrated — 34 instances of the single word
교육 ("education") sitting in a held-out frame where entities usually sit. The
numeric negatives teach nothing about unfamiliar *words*, so prose negatives with
no PII and no digits were added.

By the time they were tested, E had already fixed it a different way. Real corpus
sentences teach what an ordinary noun looks like better than twenty synthetic
templates do — E's ORG recovered to 0.965 with no prose negatives at all. Layered
on top they cost **0.034 on GEN and 0.166 on SWITCHED**. Kept in the codebase,
off by default, recorded as a negative result.

## Two ways the measurement was wrong before it was right

**An A-vs-B comparison was silently invalidated.** Two runs were queued back to
back and the generator was edited between them. The first had already imported
the old module and evaluated on 800 sentences; the second evaluated on 920.
Nothing in either output said so. `metrics.json` now records a sha256 and a count
per evaluation split, and `compare_pii_runs.py` refuses to build a table unless
they match.

**A REAL score of 0.8176 was memorisation.** Re-scoring the originally shipped
model on the new sets produced a REAL far above every experiment and above its
own reported 0.7142. `quarantine()` shuffles whatever list it is handed, and
`--corpus-limit` 2000 and 4000 build *different* lists, so their held-out slices
are not nested: **375 of the 452 REAL rows — 83% — were in that model's training
data.** Training now writes its corpus-limit beside the weights and `--eval-only`
refuses on a mismatch.

Neither of these was caught by a test. Both were caught by a number looking too
good and being checked.

## Where it stopped, and what the error bar did to these conclusions

Per-round gains on GEN looked like a clean convergence: **+0.076, +0.052, +0.011,
+0.0065**. Declaring a plateau on a difference of 0.0065 needs an error bar
rather than an assertion, so **G was run a second time with an identical
configuration and an identical seed.** Training on MPS is not reproducible, so
the difference between those two runs is pure backend non-determinism.

| set | G | G again | difference |
| --- | ---: | ---: | ---: |
| gen | 0.9687 | 0.9863 | **0.0176** |
| switched | 0.9745 | 0.9379 | **0.0366** |
| real | 0.7029 | 0.7246 | **0.0217** |

**The run-to-run spread is larger than most of the improvements this table
records.** Re-reading the seven configurations against it:

| comparison | GEN | outside noise? |
| --- | ---: | --- |
| A → B (widened frames) | +0.076 | **yes**, ~4× |
| B → C (negatives) | +0.052 | **yes**, ~3× |
| C → D → E → G | +0.011, +0.015, +0.0065 | **no** — all inside |
| C → F (prose negatives) | −0.022 | borderline |

And on SWITCHED the same shape holds: A → B (+0.222) and B → C (+0.092) are real,
F's −0.166 is real, and everything else is inside ±0.037.

### The uncomfortable part: REAL never moved

| A | B | C | D | E | F | G | G again |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6873 | 0.6927 | 0.6272 | 0.5953 | 0.7015 | 0.7076 | 0.7029 | 0.7246 |

C and D are genuine regressions — 0.060 and 0.092 below the starting point,
several times the spread. Everything from E onwards lands between 0.70 and 0.72,
against a starting configuration of 0.6873. **That net gain of roughly 0.02–0.04
is at or barely beyond the noise floor.**

So the honest summary of this whole exercise is:

- **Large, real gains on our own generator's held-out sets** — GEN +0.13 and
  SWITCHED +0.31 from A to the final configuration, both far outside noise, and
  both attributable to two changes: widening the sentence frames and adding
  negatives.
- **No demonstrable gain on real text.** The later configurations spent their
  effort recovering ground that C and D had lost, and finished roughly where the
  untouched configuration started.

That is a finding about the data, and it is the same one the dev-to-gen gap made
in the first place, one level up: **improving a synthetic generator mostly buys
performance on that synthetic generator.** REAL is the only signal here about
actual text, it covers just two of the seven types, and it did not move.

### How much to trust the error bar

It comes from **one pair of runs**. That is enough to establish that the spread
is not negligible and that differences of 0.01 cannot be resolved — which is what
it is used for — but it is not a distribution. A real confidence interval needs
several runs per configuration, which was not done. Every number in this
document is a single run.

## Which configuration shipped

**E** — widened frames, numeric negatives, widened training name pools, real text
×3 — trained at full scale.

G scored marginally higher, but E and G are not distinguishable at this noise
level and G doubles the training time for it. Where two options cannot be told
apart, the cheaper one is the right answer.

One component of E is **not individually demonstrated**: widening the Korean name
pools. On its own (C → D) it was inside the noise on GEN and *hurt* REAL. It is
retained because training otherwise sees only 8 given-name syllables, which the
data card already names as the largest known gap in the dataset — so it addresses
a documented weakness even though this experiment could not show it paying off.
That is a judgement call, and it is flagged rather than presented as a result.

Prose negatives (F) are **not** included: their regression on SWITCHED was well
outside noise.

## Honest limits of this exercise

- **Every number here is a single run** at reduced scale (10,000 synthetic
  examples rather than 20,000), chosen so seven configurations could be compared
  in an afternoon. The configuration was selected at that scale and the final
  model trained at full scale, which assumes the ranking holds. It was not
  verified.
- **GEN is a development set now.** It was read repeatedly and selected against.
  Its numbers are optimistic by construction; that is what TEST is for, with the
  caveats in [`TEST-SET-DISCLOSURE.md`](TEST-SET-DISCLOSURE.md).
- **REAL covers only PER and ORG**, so five of the seven types have no real-text
  evidence at all, and the types that improved most are exactly the ones with
  none.

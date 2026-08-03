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

## Where it stopped

Per-round gains on GEN: **+0.076, +0.052, +0.011, +0.0065**. The last step is
small enough that it needs an error bar rather than an assertion, so a replicate
of G was run with an identical configuration and seed — the difference between
them is pure MPS non-determinism, which is measured and known not to be zero.

See the design doc for what that replicate showed and which configuration
shipped.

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

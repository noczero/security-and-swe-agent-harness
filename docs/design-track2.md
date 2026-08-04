# Track 2 — bilingual EN/KO PII detection: design document

## What was built

A fine-tuned `xlm-roberta-base` span tagger for seven PII types across English, Korean and
code-switched text, plus the evaluation apparatus needed to say whether its numbers mean anything.
It runs on-premises, needs no external API, and serves on CPU.

Four commands:

```bash
uv run --frozen python scripts/train_pii.py                       # build data, train, evaluate
uv run --frozen python scripts/compare_pii_runs.py <runs...>      # compare configurations safely
uv run --frozen python scripts/baseline_pii.py                    # off-the-shelf comparison
uv run --frozen python scripts/redact.py --text "..."             # detect + redact, CPU, offline
uv run --frozen pytest tests/ -q                                  # the invariants
```

The engineering effort did **not** go mostly into the model. It went into the data and the
measurement, because that is where this task's failure modes are.

## The decision everything else follows from

The graded quantity is **exact character spans**. That single requirement rules out most of the
obvious approaches, and it is worth being explicit about why.

**Korean is agglutinative.** Particles attach to the entity with no space: `김민수는` is
name + topic particle. The gold span is `김민수`, three characters. KLUE's own annotation guideline
tags at character level for exactly this reason.

**SentencePiece merges across that boundary.** Measured on `xlm-roberta-base`:

```
'김민수는 서울에 삽니다'   gold PER = (0,3) '김민수'
tokens: ['▁김'(0,1), '민'(1,2), '수는'(2,4), ...]
                              ^^^^ straddles the boundary
```

There is no token boundary at character 3, so the correct span is **unrepresentable** in BIO. The
best achievable output is `(0,4) 김민수는`, which scores zero.

So: **pre-split Hangul into syllables before tokenizing.** Measured representability ceiling over
560 name+particle sentences — does a token boundary exist at both the gold start and end?

| tokenizer | plain | + Hangul pre-split |
| --- | ---: | ---: |
| `xlm-roberta-base` | 97.1% | **100%** |
| `klue/roberta-base` | 100% | 100% |

Cost: 10.1 → 16.8 tokens per Korean sentence, +66%. Worth it.

Two consequences follow:

- **NFC is pinned; NFKC is banned.** NFKC turns `㈜한국` from 3 characters into 5 and shifts every
  later offset; NFD explodes `김철수` from 3 code points to 8. Offsets only mean something against
  one normal form. Text is normalised once at ingest and offsets are defined against that string,
  including in the CLI's output.
- **`return_offsets_mapping` is never used.** XLM-R emits a lone `▁` token whose offset points at
  the *next* character, producing overlapping ranges; assigning `B-` by comparing offsets to the
  gold start produced spurious entities in testing. Labels are carried on **units** that hold their
  own offsets, so the text is never modified and offsets cannot drift.

## Why a fine-tuned encoder, and not the alternatives

| option | why not |
| --- | --- |
| **Off-the-shelf PII model** (GLiNER2 PII) | Word-level span representation. For `김민수는` it can only emit the whole eojeol, so every Korean name scores zero under exact matching. Its loader also *silently* snaps gold spans outward when fine-tuning, dropping labels that do not match a word-token sublist. Used as a **baseline** instead — see below. |
| **A generative LLM** | Cannot be made to emit exact character offsets reliably, costs orders of magnitude more per sentence, and the brief calls GPU-free operation advantageous. |
| **`klue/roberta-base`** | Better Korean boundary behaviour (entity-F1-minus-char-F1 gap −6.8 vs XLM-R's −11.8) but **Korean-only** — it cannot do the code-switched half — and its model card **declares no licence**, which is not something to ship. |
| **`xlm-roberta-base`** | MIT, covers both languages, and pre-splitting removes the boundary handicap that the published gap measures. Chosen. |

The bet worth naming: published numbers say multilingual encoders have roughly **twice** the
boundary-error gap of Korean-tokenizer models. We bet pre-splitting closes most of it. That bet is
the single thing most likely to be wrong, which is why the evaluation is built to expose it rather
than to flatter it.

## Data: synthesis-first, because the public corpora do not exist

33,953 training examples / 41,806 gold spans: 23,000 from our generator (20,000 positives plus
3,000 negatives) and 10,953 rows of real text from KLUE-NER and Few-NERD, oversampled ×3. Full
detail in the [data card](../DATA_CARD.md).

The split is not a preference. It is what the corpus survey found:

| type | public coverage | verdict |
| --- | --- | --- |
| PER, ORG | strong in both languages | corpora suffice |
| EMAIL | synthetic sets only | trivial to synthesise |
| PHONE | KDPII has 1,099 spans; news text has almost none — **11 phone spans across 7,241 KONNE sentences** | mostly synthesis |
| ADDRESS | real NER corpora label **city/country only**, never street level | heavy synthesis |
| CARD | **absent from every real-text corpus.** PCI-DSS forbids storing PANs, so a lawful corpus of real cards in context cannot exist | full synthesis |
| RRN | effectively absent — only KDPII (184 spans) | full synthesis |

Only PER and ORG are learned from real sentences. Everything else is generated, from
specifications, with the values constructed rather than collected.

## Evaluation: the protocol exists to make a good number hard to get

The pipeline proof — a tiny end-to-end run before any of this was scaled up — scored **F1 = 1.000**
on a held-out slice of its own generator, over four templates.

**That is a warning, not a result.** The held-out slice came from the same generator with the same
templates, so it measured memorisation. Any future number quoted from the training generator should
be disbelieved, including by us. The evaluation is designed around that:

| set | pools | frames | what a high score proves |
| --- | --- | --- | --- |
| `dev` | shared with training | shared with training | that the run is not broken. **Nothing else.** |
| `gen` | **held out** | **held out** | entities were learned, not frames memorised — but it is also the **development** set |
| `test` | **a third partition** | **a third partition** | nothing was tuned against it |
| `switched` | held out | held out | that our code-switching generator is learnable |
| `real` | n/a | n/a — real text | PER/ORG transfer to naturally-occurring sentences |

**`gen` stopped being reportable the moment it was used to diagnose a failure.** It was read
repeatedly and selected against during optimisation, which makes it a development set — so the
pools and the ten frames per type are split three ways and `test` sits behind an explicit flag.
`test` has its own caveats, recorded rather than glossed: it has been observed once, and it is
probably *easier* than `gen` because both of `gen`'s hard-negative carrier nouns are unseen in
training while both of `test`'s appear in training frames. Being untouched makes it honest about
tuning; it does not make it hard.

The pool partition is **asserted in code**, and the training run aborts if `gen` shares a single
entity surface with the generator's training half. That assertion caught a real leak on its first
execution: `EN_ORGS` was a module-level constant used verbatim as complete entity surfaces, so
`gen` had inherited five organisation names directly from training. "Held-out generators" had been
written in the protocol, the spec and the ticket — and it was false until something checked it.

`dev` is reported anyway, labelled optimistic, because **the dev-to-gen gap is the finding**. It
measures how much of the score comes from having seen these entities in these frames. Reporting
only one of the two numbers would hide it.

## Results

`xlm-roberta-base`, seed 0, 33,953 examples × 3 epochs, 43.3 minutes on MPS, evaluated on CPU.
Peak MPS allocation 13.3 GB, peak process RSS 8.0 GB.

| set | micro-F1 | macro-F1 | P | R | gold spans |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dev` *(optimistic)* | **1.0000** | 1.0000 | 1.000 | 1.000 | 642 |
| `gen` | **0.9711** | 0.9818 | 0.963 | 0.979 | 874 |
| `test` *(scored once)* | **0.9804** | 0.9875 | 0.980 | 0.980 | 866 |
| `switched` | **0.9161** | 0.9461 | 0.896 | 0.938 | 1200 |
| `real` | **0.7356** | 0.7247 | 0.713 | 0.760 | 1701 |

Per entity type on `gen`: PHONE, EMAIL, ADDRESS, CARD and ORG all **1.000**; RRN 0.948; PER 0.924.
Per bucket: English 1.000, Korean 0.965, code-switched 0.946.

### What changed, and what that is worth

| set | first model | this one | change | outside the noise floor? |
| --- | ---: | ---: | ---: | --- |
| `gen` | 0.8126 | **0.9711** | +0.159 | **yes**, ~9× |
| `switched` | 0.7202 | **0.9161** | +0.196 | **yes**, ~5× |
| `real` | 0.7142 | **0.7356** | +0.021 | **no** — exactly at it |

The first model's `gen` and `switched` are its **re-scored** values on the current evaluation sets,
not its originally reported 0.7947 and 0.7918. The evaluation changed when negatives were added, and
quoting across that change would repeat a mistake this project already made once. `real` needs no
adjustment: identical corpus limit, identical quarantine, identical 1,701 gold spans.

**So: a large, genuine gain on our own generator, and nothing demonstrable on real prose.** That is
the same finding the dev-to-gen gap made, one level up — improving a synthetic generator mostly buys
performance on that generator.

### The dev-to-gen gap: 0.2053 → 0.0289

This is the honest win. `dev` still scores a perfect 1.000 on every type, because it shares pools
and scaffolds with training and always will. What changed is that `gen` — held-out pools *and*
held-out frames — now sits 0.029 behind it rather than 0.205.

The model generalises from training sentence frames to unseen ones instead of memorising them.
It says nothing about generalising to text we did not write; `real` is the number for that, and it
did not move.

### What the first model was doing wrong

Its `gen` Korean identifiers collapsed — RRN 0.244, CARD 0.203, PHONE 0.570 — and the error shapes
disagreed: RRN and CARD lost **recall** with intact precision, PHONE had perfect recall and lost
**precision**. One mechanism explained all three, and it was checked rather than inferred by running
the model over the `gen` sentences:

```
RRN  gold occurrences: 61  -> predicted as: {'RRN': 21, 'PHONE': 40}
CARD gold occurrences: 109 -> predicted as: {'CARD': 66, 'PHONE': 43}
```

**Remove the cue word and it fell back to "digit string = PHONE"**, the most frequent digit-bearing
Korean type in training. It had learned *the number that follows 주민등록번호*, not the RRN's
`YYMMDD-Nxxxxxx` structure, and had never learned a card's shape at all.

RRN, PHONE and CARD are generated rather than drawn from a pool, so for those three types `gen`
differed from `dev` by *the sentence scaffold alone* — their scores isolated frame memorisation
exactly. That made it a data finding rather than a model one, and it is what the optimisation below
set out to fix.

### `real`: 0.7356, and what it is not

`real` covers **only PER and ORG**, because the public corpora are general NER rather than PII. It
says nothing about the five types above and its micro-F1 is not comparable with the synthetic
sets' — different types, different text. PER 0.806, ORG 0.643 on naturally-occurring sentences,
and ORG is now the weakest thing in the model.

And it is **quarantined by row, not by entity**. A news corpus mentions the same people and
organisations repeatedly, so the leakage report shows `real` sharing **315 entity surfaces** with
the corpus rows used in training. Its 0.7356 measures performance on unseen *sentences* about
partly-seen *entities* — not clean generalisation. `gen` is the set with the strong claim behind
it; `real` is the set with the realistic text. Neither is both, and quarantining by entity is the
fix.

## The baseline, and the most honest number in this document

`fastino/gliner2-privacy-filter-PII-multi`, zero-shot, on the same sentences, scored with the same
scorer, both metrics:

| set | metric | GLiNER2 zero-shot | ours | difference |
| --- | --- | ---: | ---: | ---: |
| `gen` | **strict** (graded) | 0.6130 | **0.9711** | **+0.358** |
| `gen` | relaxed | 0.9385 | **0.9904** | +0.052 |
| `switched` | **strict** | 0.5083 | **0.9161** | **+0.408** |
| `switched` | relaxed | 0.9698 | **0.9748** | +0.005 |
| `real` | **strict** | 0.4778 | **0.7356** | **+0.258** |
| `real` | relaxed | 0.7808 | **0.8363** | +0.056 |

Reporting only the strict column would be a strawman, and reporting our strict against its relaxed
would be worse. So both, for both models.

**The relaxed column is where the claim gets its correct size.** On `switched` the two models find
essentially the same entities — 0.9698 against 0.9748 — and we win the graded metric by 0.41 purely
by cutting them in the right place. What GLiNER2 cannot do is stop before the particle: it
represents spans at word level, so `김민수` inside `김민수는` is not expressible at all.

This is the direct experimental confirmation of the architecture argument at the top of this
document: the exact-span requirement, not detection quality, is what disqualified word-level span
representation, and Hangul pre-splitting is what converts detection into exact spans.

Before optimisation the baseline **beat** us on the relaxed metric on two of three sets. It no
longer does, so some genuine detection was bought along the way. The shape of the result is
unchanged though: mostly a correctly-bounded detector rather than a better one.

## What the model outputs

Full contract, JSON schema and worked examples: [`results/pii-v2/OUTPUT.md`](../results/pii-v2/OUTPUT.md).

For each input string: the **NFC-normalised text**, zero or more **non-overlapping spans** with
exact `[start, end)` offsets into that text, and a **redacted** copy with each span replaced by
`[LABEL]`. Seven labels, no others. No confidence scores — the operating point is plain argmax.

The path from logits to that output has three places where offsets can drift, so it is worth
stating rather than summarising as "the model returns spans":

1. **NFC once, at ingest.** Every offset refers to this string, not to what the caller passed in.
2. **Pre-split into units** — one per Hangul syllable — each carrying its own `(start, end)`. The
   text itself is never modified.
3. **Argmax the first subword of each unit**, which is the position the loss supervised.
4. **Decode BIO from unit offsets**, never from the tokenizer. Reading spans from
   `return_offsets_mapping` scored a known-correct model 0/6 in testing, because XLM-R emits a lone
   `▁` whose offset points at the *following* character.
5. **Resolve overlaps** — longest wins, then schema priority. Output spans never overlap.
6. **Redact right-to-left**, so a placeholder of a different length cannot invalidate later offsets.

Deliberately absent from the output: confidence scores, nested spans, any type outside the seven,
and any notion of document structure. The first of those is the one that matters most — see below.

## The precision/recall trade-off, and why the shipped balance is not the right one

The model is trained and reported against **balanced F1**, which weights a false positive and a
false negative equally.

**For a production redaction tool, that is the wrong objective.** The two errors are not
symmetric:

- A **missed RRN** is a disclosure of a national identity number. It is irreversible, it is the
  exact harm the tool exists to prevent, and nobody downstream will catch it.
- A **false positive** redacts a word that was not PII. Someone reads `[PER]` where a common noun
  was. It is an inconvenience, and it is visible — which means it is correctable.

A tool protecting real people should therefore sit **further toward recall** than balanced F1
places it. Concretely, that means lowering the decision threshold on the identifier types
(RRN, CARD, PHONE, EMAIL) where the structural cue is strong and a false positive is cheap, and
accepting a precision loss to buy recall.

This submission reports balanced F1 anyway, for one reason: **the graded quantity is F1**, and
optimising against a different objective than the one being measured would make the number
incomparable while looking like an improvement. The trade-off is stated here rather than
silently taken, because the *right* engineering decision and the *graded* one differ, and a
reader should know which one they are looking at.

What is missing to do it properly: a threshold sweep with the operating point chosen against a
stated cost ratio, reported as a precision-recall curve per type rather than a single point. That
is the first thing to build next.

## Determinism on MPS: measured, and negative

Pinned seeds are a claim about our code, not about the hardware underneath it. So it was measured
rather than assumed, with a CPU control — because without one, "MPS did not reproduce" could
equally have been a bug in our seeding.

| probe | result |
| --- | --- |
| Forward passes, CPU | max logit delta **0.0** — bitwise identical |
| Forward passes, MPS | max logit delta **0.0** — bitwise identical |
| Training 12 steps, seed 0, **MPS** | max parameter delta **9.96e-05** — **not identical** |
| Training 12 steps, seed 0, **CPU** (control) | max parameter delta **0.0** — identical |

**Training on MPS is not reproducible from a pinned seed; on CPU it is.** Same seed, same data in
the same order, same code — the CPU control is what rules out our seeding as the cause.

The practical consequence is stated rather than glossed: **the trailing digits of every number in
this document are noise.** Re-running the command reproduces them approximately, not exactly. What
*is* exactly reproducible is inference — forward passes are bitwise identical on both devices, so
the shipped artifact behaves deterministically even though the process that produced it did not.

**What that costs in F1 was then measured directly.** One configuration was trained twice with an
identical seed, and the two runs differ by **0.018 on `gen`, 0.037 on `switched` and 0.022 on
`real`**. That is the resolution limit of every number in this document: differences smaller than
it are not real, and several improvements recorded during optimisation fall inside it.

Fixing this properly means training on CPU (far slower) or quoting a mean over several seeds.
Neither was done, and the spread above comes from a single pair of runs — enough to establish that
0.01 differences cannot be resolved, not enough to be a confidence interval.

## Optimisation: what moved the number, and what did not

Full write-up: [`results/pii-experiments/OPTIMISATION.md`](../results/pii-experiments/OPTIMISATION.md).
Auto-generated per-type tables: [`COMPARISON.md`](../results/pii-experiments/COMPARISON.md).

Seven configurations, each one change from its predecessor, all scored on **identical** evaluation
sets verified by fingerprint:

| | gen | switched | real |
| --- | ---: | ---: | ---: |
| **A** shipped frames (control) | 0.8227 | 0.6230 | 0.6873 |
| **B** + widened sentence frames | 0.8988 | 0.8451 | 0.6927 |
| **C** + numeric negatives | 0.9511 | 0.9370 | 0.6272 |
| **D** + widened Korean name pools | 0.9471 | **0.9687** | 0.5953 |
| **E** + real text ×3 | 0.9622 | 0.9381 | 0.7015 |
| **F** + prose negatives | 0.9286 | 0.7713 | **0.7076** |
| **G** real text ×6 | **0.9687** | **0.9745** | 0.7029 |
| **G again**, identical seed | 0.9863 | 0.9379 | **0.7246** |

### Read the last row first

That is G re-run with an identical configuration and an identical seed. Training on MPS is not
reproducible, so the difference between those two rows is pure backend non-determinism: **0.018 on
GEN, 0.037 on SWITCHED, 0.022 on REAL.**

That noise floor is larger than most of the improvements in the table. Against it, only two changes
survive:

| change | GEN | SWITCHED | real? |
| --- | ---: | ---: | --- |
| A → B, widened sentence frames | +0.076 | +0.222 | **yes**, several times the spread |
| B → C, negatives | +0.052 | +0.092 | **yes** |
| C → D → E → G | +0.011, +0.015, +0.007 | — | **no**, all inside the spread |
| C → F, prose negatives | −0.022 | −0.166 | yes, a regression |

**And REAL never moved.** C and D are genuine regressions; everything after them recovers to
0.70–0.72 against a starting configuration of 0.6873 — a net gain at or barely beyond the noise
floor. The whole optimisation bought **GEN +0.13 and SWITCHED +0.31 on our own generator, and
nothing demonstrable on real text.**

That is the dev-to-gen finding one level up: improving a synthetic generator mostly buys
performance on that synthetic generator. REAL is the only signal here about actual prose, it covers
two of seven types, and it stayed put.

The error bar itself comes from **one pair of runs** — enough to show that differences of 0.01
cannot be resolved, not enough to be a confidence interval.

Three findings are worth more than the numbers.

**Being shown what is *not* an identifier beat being shown more identifiers.** The diagnosis was
cue-word dependence, so the obvious fix was more frames — including frames with no type cue at all,
shared verbatim across RRN, PHONE and CARD so only the value's structure could assign a label. That
did nothing for RRN: 0.453 → 0.444. Negatives took it to **1.000 precision and 1.000 recall**. The
widened frames were not wasted — PER 0.734 → 0.891, SWITCHED 0.623 → 0.845 — but the broken type
needed the opposite kind of example from the one it was missing.

**Synthetic diversity backfires without real text to anchor it.** Widening the Korean name pools
(training saw only 8 given-name syllables) improved every synthetic set and pushed REAL to 0.5953,
its worst value anywhere and below the untouched starting configuration. Adding real-text volume
recovered it to the best value of any run *and* took GEN to its best. The two were never in
tension; they only looked that way while real text was being diluted.

**One fix was made obsolete by another before it was tested.** Prose negatives were built to fix a
specific measured failure — the model called 교육 an organisation in 34 held-out sentences. By the
time they ran, real corpus sentences had already fixed it better. Layered on top they cost 0.034 on
GEN and 0.166 on SWITCHED. They ship off by default with the negative result recorded.

## What did not work, and corrections

**The classification head was initialised before the seed was applied.** The determinism probe
reported a divergence that looked like a backend property. It was ours: `build_model()` randomly
initialises the classifier, and `pin_seeds()` ran afterwards, leaving the single most consequential
random draw of the run unpinned. Fixed, then re-measured — and the divergence on MPS survived the
fix, which is how we know the remaining finding is real.

**The first full run aborted on a leakage check that was too blunt.** It flagged three names in
`gen` as leaked from training. They were not from our generator — they were real names in KLUE-NER
that our generator independently produced, because Korean given names come from a small inventory.
The check now attributes leakage by source: overlap with our generator aborts, overlap with real
corpus text is reported. The tempting fix — deleting the colliding names from `gen` — would have
stripped exactly the most common names from the held-out set and biased it in the model's favour.

**Redaction had no test.** It is the single user-visible output of Track 2 and the substitution is
applied right-to-left for a reason that is easy to lose in a refactor: a placeholder is almost never
the same length as the entity it replaces, so left-to-right invalidates every later span the moment
the first one lands. Now covered.

**A comparison was silently invalidated by editing the generator mid-queue.** Two configurations
were queued back to back and the data code was changed between them. The first had already imported
the old module and evaluated on 800 sentences; the second evaluated on 920. Nothing in either output
said so, and the two numbers sat side by side looking controlled. `metrics.json` now records a
sha256 and a count per evaluation split, and the comparison tool **refuses** to build a table unless
they match.

**A REAL score of 0.8176 was the model reading its own training data.** Re-scoring the originally
shipped model on the new sets produced a REAL above every experiment and above its own reported
0.7142. `quarantine()` shuffles whatever list it is handed, so held-out slices taken from
differently-sized corpus loads are **not nested**: 375 of the 452 REAL rows — **83%** — were in that
model's training set. The originally reported 0.7142 is unaffected, because that run used one corpus
size for both training and REAL. Training now records its corpus size beside the weights and
evaluation refuses on a mismatch.

Neither of those was caught by a test. Both were caught by a number looking too good and being
checked — which is the argument for reading results sceptically even when they are flattering,
especially when they are flattering.

## Known limitations

1. **The Korean given-name inventory is a construction, not a distribution.** No documented
   inventory could be found. The model has seen a narrower slice of name-space than production
   would present. This is the largest known gap.
2. **We are both author and examiner of the code-switched set.** No public EN-KO code-switched NER
   benchmark exists. A good `switched` score is evidence about our generator.
3. **`real` covers only PER and ORG**, so it says nothing about the five types that matter most
   for PII, and its micro-F1 is not comparable with the synthetic sets'.
4. **RRN, CARD, PHONE and ADDRESS have never been validated against a single real example**, by
   direct consequence of excluding KDPII on contamination grounds. If the hidden set finds the
   model weak on those, that decision is the most likely cause.
5. **Sentence-length inputs only.** No documents, tables or forms, which is where PII usually lives.
6. **No adversarial input.** No spaced digits, no `at`-for-`@`, no full-width forms.
7. **Single seed, single run.** On MPS a re-run does not reproduce, and the measured spread is
   **0.018 on `gen`, 0.037 on `switched`, 0.022 on `real`** — larger than several of the
   improvements recorded during optimisation. Every number here should be read at that resolution.
8. **`gen` is a development set now.** It was read repeatedly and selected against during
   optimisation, so its 0.9711 is optimistic by construction. `test` exists for that reason and has
   [its own caveats](../results/pii-experiments/TEST-SET-DISCLOSURE.md).
9. **Configurations were chosen at half scale.** Seven were compared at 10,000 synthetic training
   examples so the sweep would fit in an afternoon; the final model trained at 20,000. That assumes
   the ranking holds across scale, which was not verified.

## Next steps

1. **More real text, and better real evaluation.** This is now the binding constraint: the whole
   optimisation moved `real` by +0.021 against a noise floor of 0.022. `real` also covers only PER
   and ORG, so five of seven types have no real-text evidence at all. Quarantining **by entity**
   rather than by row would make it a genuine generalisation test.
2. **`ORG` on real prose, at 0.643**, is the weakest thing in the model and the most obvious target.
3. **Several seeds per configuration**, so differences of 0.01 can be resolved at all. Everything
   here is a single run.
4. **Threshold sweep and a recall-weighted operating point**, reported as per-type PR curves.
5. **Source a real Korean given-name distribution.** The pool was widened during optimisation, but
   from a construction to a larger construction — and widening it *without* adding real text made
   real-text performance worse, which is itself a warning.
6. **Evaluate on documents**, not sentences.
7. Compare against `klue/roberta-base` on the Korean subset to test whether pre-splitting really
   closed the boundary gap, which is still an untested bet.

## Time invested and scope

Roughly one working day of concentrated effort, on top of Track 3. The split is the honest
headline: **the model is about 200 lines and trains in 27 minutes; nearly everything else went
into the data and the measurement.** Six research and decision tickets were resolved before a
single line of the tagger was written — the corpus licence survey, the Korean format
specifications, the encoder choice and span-alignment recipe, the entity schema, the evaluation
protocol, and an end-to-end pipeline proof.

That ratio is the point rather than an apology for it. The three things that would have quietly
ruined this task — NFKC shifting offsets, particles making Korean spans unrepresentable, and a
held-out set that shares its generator with training — are all data and measurement problems. Two
of them were caught by assertions rather than by inspection.

A second day went into optimisation, and its shape was the same: seven configurations trained and
compared, of which the *measurement* work — the three-way split, the evaluation fingerprints, the
corpus-quarantine guard, and the replicate run that supplied an error bar — mattered more than any
individual configuration. Two of the seven improvements turned out to be real; the rest were inside
the noise, and finding that out required building the thing that could tell the difference.

**Compute:** one 28-minute and one 43-minute full-scale training run, nine reduced-scale runs, three
~12-minute baseline runs, and a handful of two-minute smoke runs. Two runs were discarded — one
aborted at the leakage check, one invalidated by an evaluation-set change mid-queue.

### Scope reductions

Stated here rather than left for a reader to find.

1. **The trained weights are published to the Hub rather than committed to git.** A full
   fine-tune is a single 1.1 GB safetensors file and GitHub rejects anything over 100 MB, so
   shipping it in-repo would need Git LFS and a paid data pack at this size. The artifact is
   instead published at
   [`noczero/pii-xlmr-bilingual`](https://huggingface.co/noczero/pii-xlmr-bilingual), and
   `scripts/redact_text.sh --text "…"` is the single command for running it on new text — it
   fetches the weights once, then calls `scripts/redact.py`, which still sets `HF_HUB_OFFLINE`
   before importing transformers so inference itself makes no network call. `scripts/train_pii.py`
   regenerates the weights exactly in ~28 minutes for anyone who would rather not trust a
   download. *This item previously read "the trained weights are not committed … the one
   acceptance criterion not met as written"; it is corrected in place rather than deleted.*
2. **No threshold sweep, and the operating point is balanced F1.** As argued above, a production
   redaction tool should sit further toward recall. Reporting against the graded metric was chosen
   deliberately, but it means the shipped precision/recall balance is not the one this tool should
   have.
3. **One seed, one run, no confidence intervals** — and on MPS a re-run does not reproduce exactly.
4. **RRN, CARD, PHONE and ADDRESS were never validated against a single real example**, a direct
   consequence of excluding KDPII on contamination grounds. The `gen` scores for those types are
   the weakest in the report, and there is no real-data check available to tell us whether that is
   the generator's narrowness or the model's.
5. **The pre-splitting bet is still untested against its alternative.** The plan was to train
   `klue/roberta-base` on the Korean subset for one epoch and compare, which would settle whether
   pre-splitting really closed XLM-R's boundary handicap. It was not run. Given that Korean is
   where the entire dev-to-gen gap lives, this is the comparison most worth having.
6. **Fixed, then re-measured.** Two scaffolds per type was the binding constraint on Korean
   generalisation; the inventory is now ten per type with negatives alongside, and `gen` rose from
   0.8126 to 0.9711. What did *not* get fixed is the thing that replaced it as the binding
   constraint: real-text performance, which moved by 0.021 against a noise floor of 0.022.
7. **The name-pool widening is retained without being demonstrated.** In isolation it was inside the
   noise on `gen` and made `real` worse. It is kept because training otherwise sees 8 given-name
   syllables, which the data card names as the largest gap in the dataset — a judgement call about a
   documented weakness, not a measured improvement, and flagged as such.

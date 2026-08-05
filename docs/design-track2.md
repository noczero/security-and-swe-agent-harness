# Track 2 — bilingual EN/KO PII detection: design document

## What we built

We built a fine-tuned `xlm-roberta-base` span tagger for seven PII types, across English, Korean and
code-switched text. We also built the evaluation apparatus that shows if its numbers have a meaning.
The tagger runs on premises, it needs no external API, and it serves on a CPU.

There are four commands:

```bash
uv run --frozen python scripts/train_pii.py                       # build data, train, evaluate
uv run --frozen python scripts/compare_pii_runs.py <runs...>      # compare configurations safely
uv run --frozen python scripts/baseline_pii.py                    # off-the-shelf comparison
uv run --frozen python scripts/redact.py --text "..."             # detect + redact, CPU, offline
uv run --frozen pytest tests/ -q                                  # the invariants
```

The engineering effort did **not** go mostly to the model. It went to the data and the measurement,
because the failure modes of this task are there.

## The decision that controls each other decision

The graded quantity is an **exact character span**. That one requirement excludes most of the obvious
methods, and the reason is important.

**Korean is agglutinative.** A particle attaches to the entity with no space: `김민수는` is a name and
a topic particle. The gold span is `김민수`, which is three characters. The annotation guideline of
KLUE tags at character level for exactly this reason.

**SentencePiece merges across that boundary.** This is a measurement on `xlm-roberta-base`:

```
'김민수는 서울에 삽니다'   gold PER = (0,3) '김민수'
tokens: ['▁김'(0,1), '민'(1,2), '수는'(2,4), ...]
                              ^^^^ straddles the boundary
```

There is no token boundary at character 3, so BIO **cannot represent** the correct span. The best
possible output is `(0,4) 김민수는`, and it scores zero.

So we **split Hangul into syllables before we tokenize**. This is the measured representability
limit, across 560 sentences with a name and a particle. It asks if a token boundary exists at both
the gold start and the gold end:

| tokenizer | plain | + Hangul pre-split |
| --- | ---: | ---: |
| `xlm-roberta-base` | 97.1% | **100%** |
| `klue/roberta-base` | 100% | 100% |

The cost is 10.1 → 16.8 tokens for each Korean sentence, which is +66%. The cost is acceptable.

Two consequences follow:

- **NFC is pinned. NFKC is not permitted.** NFKC changes `㈜한국` from 3 characters to 5 characters
  and moves each offset after it. NFD changes `김철수` from 3 code points to 8. An offset has a
  meaning against one normal form only. We normalise the text one time when it enters, and we define
  each offset against that string. This includes the output of the CLI.
- **We never use `return_offsets_mapping`.** XLM-R writes a single `▁` token whose offset points at
  the *next* character, and this makes ranges that overlap. In our tests, a `B-` assignment from a
  comparison of the offsets against the gold start made false entities. We carry the labels on
  **units** that hold their own offsets. So the text never changes, and the offsets cannot move.

## Why we selected a fine-tuned encoder, and not the alternatives

| option | why we refused it |
| --- | --- |
| **An off-the-shelf PII model** (GLiNER2 PII) | It represents a span at word level. For `김민수는` it can write only the full eojeol, so each Korean name scores zero with exact matching. Its loader also moves gold spans outward *with no message* during a fine-tune, and it discards labels that do not match a sublist of word tokens. We use it as a **baseline** instead. See below. |
| **A generative LLM** | We cannot make it write exact character offsets reliably. It costs many orders of magnitude more for each sentence. And the brief says that operation without a GPU is an advantage. |
| **`klue/roberta-base`** | Its Korean boundary behaviour is better (the entity-F1 minus char-F1 gap is −6.8, against −11.8 for XLM-R). But it is **Korean only**, so it cannot do the code-switched half. And its model card **declares no licence**, which we must not ship. |
| **`xlm-roberta-base`** | MIT licence, both languages, and the pre-split removes the boundary problem that the published gap measures. We selected this model. |

One assumption is important. Published numbers say that a multilingual encoder has about **two
times** the boundary-error gap of a model with a Korean tokenizer. We assume that a pre-split closes
most of this gap. This assumption is the item most likely to be wrong, and this is why we built the
evaluation to show the problem instead of to hide it.

## Data: synthesis first, because the public corpora do not exist

There are 33,953 training examples and 41,806 gold spans. 23,000 examples come from our generator
(20,000 positives and 3,000 negatives). 10,953 rows are real text from KLUE-NER and Few-NERD, at 3
times the sample rate. The [data card](../DATA_CARD.md) gives the full detail.

This division is not a preference. It is the result of the corpus survey:

| type | public coverage | result |
| --- | --- | --- |
| PER, ORG | strong in both languages | the corpora are enough |
| EMAIL | synthetic sets only | easy to synthesise |
| PHONE | KDPII has 1,099 spans. News text has almost none: **11 phone spans across 7,241 KONNE sentences** | mostly synthesis |
| ADDRESS | real NER corpora label the **city and the country only**, and never the street | mostly synthesis |
| CARD | **absent from each real-text corpus.** PCI-DSS does not permit storage of a PAN, so a lawful corpus of real cards in context cannot exist | full synthesis |
| RRN | effectively absent. Only KDPII has them (184 spans) | full synthesis |

The model learns only PER and ORG from real sentences. It learns each other type from generated
text, made from specifications, with values that we construct and do not collect.

## Evaluation: the protocol exists to make a good number difficult to get

The proof of the pipeline was a small end-to-end run, before we increased the scale. It scored
**F1 = 1.000** on a held-out slice of its own generator, across four templates.

**This is a warning, and not a result.** The held-out slice came from the same generator with the
same templates, so it measured memorisation. No one must believe a future number from the training
generator, and this includes us. The evaluation is designed around this:

| set | pools | frames | what a high score proves |
| --- | --- | --- | --- |
| `dev` | same as training | same as training | that the run is not broken. **Nothing more.** |
| `gen` | **held out** | **held out** | that the model learned the entities and did not memorise the frames. But it is also the **development** set |
| `test` | **a third partition** | **a third partition** | that we tuned nothing against it |
| `switched` | held out | held out | that our code-switching generator is learnable |
| `real` | not applicable | not applicable. It is real text | that PER and ORG transfer to natural sentences |

**`gen` stopped being reportable when we used it to diagnose a failure.** We read it many times and
selected against it during the optimisation, and this makes it a development set. So we divide the
pools and the ten frames for each type three ways, and `test` is behind an explicit flag. `test` has
its own warnings, and we record them instead of a summary. We observed it one time. And it is
probably *less difficult* than `gen`, because training does not contain the two hard-negative carrier
nouns of `gen`, but both carrier nouns of `test` occur in the training frames. `test` is honest about
tuning because we did not touch it. That does not make it difficult.

The pool partition is **asserted in code**. The training run stops if `gen` shares one entity surface
with the training half of the generator. That assertion found a real leak the first time it ran.
`EN_ORGS` was a module-level constant, in use word for word as complete entity surfaces, so `gen` had
five organisation names directly from training. The protocol, the specification and the ticket all
said "held-out generators". This was false until a check found the problem.

We report `dev` anyway, with the label "optimistic", because **the dev-to-gen gap is the finding**.
The gap measures how much of the score comes from a view of these entities in these frames. To report
only one of the two numbers would hide the gap.

## Results

`xlm-roberta-base`, seed 0, 33,953 examples × 3 epochs, 43.3 minutes on MPS, evaluated on a CPU. The
peak MPS allocation is 13.3 GB, and the peak process RSS is 8.0 GB.

| set | micro-F1 | macro-F1 | P | R | gold spans |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dev` *(optimistic)* | **1.0000** | 1.0000 | 1.000 | 1.000 | 642 |
| `gen` | **0.9711** | 0.9818 | 0.963 | 0.979 | 874 |
| `test` *(scored one time)* | **0.9804** | 0.9875 | 0.980 | 0.980 | 866 |
| `switched` | **0.9161** | 0.9461 | 0.896 | 0.938 | 1200 |
| `real` | **0.7356** | 0.7247 | 0.713 | 0.760 | 1701 |

For each entity type on `gen`: PHONE, EMAIL, ADDRESS, CARD and ORG are all **1.000**. RRN is 0.948,
and PER is 0.924. For each bucket: English is 1.000, Korean is 0.965, and code-switched is 0.946.

### What changed, and the value of the change

| set | first model | this model | change | outside the noise floor? |
| --- | ---: | ---: | ---: | --- |
| `gen` | 0.8126 | **0.9711** | +0.159 | **yes**, by about 9× |
| `switched` | 0.7202 | **0.9161** | +0.196 | **yes**, by about 5× |
| `real` | 0.7142 | **0.7356** | +0.021 | **no**. It is at the noise floor |

The `gen` and `switched` values for the first model are **new scores** on the current evaluation
sets. They are not its first reported values of 0.7947 and 0.7918. The evaluation changed when we
added the negatives, and a quotation across that change would repeat a mistake that this project
already made one time. `real` needs no correction: the same corpus limit, the same quarantine and the
same 1,701 gold spans.

**So there is a large and true gain on our own generator, and we can show nothing on real prose.**
This is the same finding as the dev-to-gen gap, one level higher. An improvement to a synthetic
generator mostly gives performance on that generator.

### The dev-to-gen gap: 0.2053 → 0.0289

This is the true result. `dev` still scores a perfect 1.000 on each type, because it shares its pools
and its scaffolds with training, and it always will. The change is that `gen`, which has held-out
pools *and* held-out frames, is now 0.029 behind `dev` instead of 0.205.

The model now goes correctly from the training sentence frames to new frames. It does not memorise
them. This tells us nothing about text that we did not write. `real` is the number for that, and it
did not move.

### What the first model did wrong

Its Korean identifiers on `gen` failed: RRN 0.244, CARD 0.203 and PHONE 0.570. The error shapes did
not agree. RRN and CARD lost **recall** with correct precision, but PHONE had perfect recall and lost
**precision**. One mechanism explains all three. We did not infer the mechanism. We checked it, and
ran the model over the `gen` sentences:

```
RRN  gold occurrences: 61  -> predicted as: {'RRN': 21, 'PHONE': 40}
CARD gold occurrences: 109 -> predicted as: {'CARD': 66, 'PHONE': 43}
```

**Remove the cue word, and the model returns to "a string of digits is a PHONE"**, which is the most
frequent Korean type with digits in the training data. The model learned *the number that comes after
주민등록번호*. It did not learn the `YYMMDD-Nxxxxxx` structure of an RRN, and it never learned the
shape of a card.

RRN, PHONE and CARD are generated, and they do not come from a pool. So for these three types, `gen`
is different from `dev` by *the sentence scaffold only*. Their scores isolate the memorisation of the
frames exactly. This makes it a finding about the data, and not about the model. It is what the
optimisation below corrects.

### `real`: 0.7356, and what it is not

`real` covers **only PER and ORG**, because the public corpora are general NER and not PII. It tells
us nothing about the five other types, and its micro-F1 is not comparable with the micro-F1 of the
synthetic sets, because the types and the text are different. PER is 0.806 and ORG is 0.643 on
natural sentences, and ORG is now the weakest part of the model.

`real` is also **quarantined by row, not by entity**. A news corpus writes about the same people and
the same organisations many times. So the leakage report shows that `real` shares **315 entity
surfaces** with the corpus rows in training. Its 0.7356 measures the performance on new *sentences*
about *entities* that the model saw in part. It is not clean generalisation. `gen` is the set with
the strong claim behind it, and `real` is the set with realistic text. Neither set is both, and a
quarantine by entity is the correction.

## The baseline, and the most honest number in this document

This is `fastino/gliner2-privacy-filter-PII-multi`, zero-shot, on the same sentences, with the same
scorer, on both metrics:

| set | metric | GLiNER2 zero-shot | ours | difference |
| --- | --- | ---: | ---: | ---: |
| `gen` | **strict** (graded) | 0.6130 | **0.9711** | **+0.358** |
| `gen` | relaxed | 0.9385 | **0.9904** | +0.052 |
| `switched` | **strict** | 0.5083 | **0.9161** | **+0.408** |
| `switched` | relaxed | 0.9698 | **0.9748** | +0.005 |
| `real` | **strict** | 0.4778 | **0.7356** | **+0.258** |
| `real` | relaxed | 0.7808 | **0.8363** | +0.056 |

A report of the strict column only would be unfair. A report of our strict score against its relaxed
score would be worse. So we give both columns, for both models.

**The relaxed column gives the claim its correct size.** On `switched`, the two models find almost
the same entities (0.9698 against 0.9748). We win the graded metric by 0.41, and only because we cut
the spans in the correct place. GLiNER2 cannot stop before the particle, because it represents a span
at word level. So it cannot express `김민수` inside `김민수는`.

This is the direct experimental confirmation of the architecture argument at the top of this
document. The exact-span requirement excluded word-level span representation. The quality of the
detection did not. And the Hangul pre-split is what changes a detection into an exact span.

Before the optimisation, the baseline had a **better** relaxed score than our model on two of the
three sets. It no longer does, so we also got some true detection. But the shape of the result does
not change: this is a detector with correct boundaries, more than it is a better detector.

## What the model gives you

[`results/pii-v2/OUTPUT.md`](../results/pii-v2/OUTPUT.md) gives the full contract, the JSON schema
and worked examples.

For each input string, the model gives the **NFC-normalised text**, zero or more **spans that do not
overlap** with exact `[start, end)` offsets into that text, and a **redacted** copy in which
`[LABEL]` replaces each span. There are seven labels and no others. There are no confidence scores,
because the operating point is a simple argmax.

The path from the logits to that output has three places where an offset can move. So we state the
path here instead of a summary such as "the model returns spans":

1. **NFC one time, when the text enters.** Each offset refers to this string, and not to the string
   that the caller gave.
2. **A pre-split into units**, one for each Hangul syllable. Each unit carries its own
   `(start, end)`. The text itself never changes.
3. **An argmax on the first subword of each unit**, which is the position that the loss supervised.
4. **A BIO decode from the unit offsets**, and never from the tokenizer. In our tests, a read of the
   spans from `return_offsets_mapping` scored a known-correct model 0 of 6, because XLM-R writes a
   single `▁` whose offset points at the *next* character.
5. **A resolution of the overlaps.** The longest span wins, then the schema priority decides. The
   output spans never overlap.
6. **A redaction from right to left**, so that a placeholder with a different length cannot make a
   later offset invalid.

These items are deliberately absent from the output: confidence scores, nested spans, any type
outside the seven, and any concept of document structure. The first item is the most important. See
below.

## The trade-off between precision and recall, and why the shipped balance is not the correct one

We train the model and report it against **balanced F1**, which gives the same weight to a false
positive and to a false negative.

**For a production redaction tool, this is the wrong objective.** The two errors are not symmetric:

- An **RRN that the model does not find** is a disclosure of a national identity number. You cannot
  reverse it. It is the exact harm that the tool must prevent, and no person after the tool will find
  it.
- A **false positive** redacts a word that is not PII. A person reads `[PER]` where a common noun
  was. This is an inconvenience, and it is visible. So a person can correct it.

So a tool that protects real people must sit **nearer to recall** than balanced F1 puts it. In
practice, this means a lower decision threshold on the identifier types (RRN, CARD, PHONE and EMAIL),
where the structural cue is strong and a false positive is cheap. It means that we accept less
precision to get more recall.

This submission reports balanced F1 for one reason: **the graded quantity is F1**. To optimise
against a different objective from the measured objective makes the number not comparable, and it
looks like an improvement. We state the trade-off here instead of a silent decision, because the
*correct* engineering decision and the *graded* decision are different. A reader must know which one
they see.

To do this correctly, we need a threshold sweep. The operating point must come from a stated cost
ratio, and the report must be a precision-recall curve for each type, and not one point. This is the
first item to build next.

## Determinism on MPS: measured, and negative

Pinned seeds are a claim about our code. They are not a claim about the hardware below it. So we
measured this instead of an assumption, with a CPU control. Without a control, "MPS did not
reproduce" can also be a bug in our seeding.

| probe | result |
| --- | --- |
| Forward passes, CPU | maximum logit difference **0.0**. Identical bit for bit |
| Forward passes, MPS | maximum logit difference **0.0**. Identical bit for bit |
| Training 12 steps, seed 0, **MPS** | maximum parameter difference **9.96e-05**. **Not identical** |
| Training 12 steps, seed 0, **CPU** (control) | maximum parameter difference **0.0**. Identical |

**Training on MPS is not reproducible from a pinned seed. On a CPU it is reproducible.** The seed is
the same, the data is the same in the same order, and the code is the same. The CPU control excludes
our seeding as the cause.

We state the practical consequence and do not hide it: **the last digits of each number in this
document are noise.** If you run the command again, it reproduces them approximately, and not
exactly. Inference *is* exactly reproducible. The forward passes are identical bit for bit on both
devices, so the shipped artifact behaves deterministically, although the process that made it did
not.

**We then measured the cost of this in F1 directly.** We trained one configuration two times with an
identical seed, and the two runs are different by **0.018 on `gen`, 0.037 on `switched` and 0.022 on
`real`**. This is the resolution limit of each number in this document. A difference smaller than
this is not real, and several improvements from the optimisation are inside it.

A correct solution needs training on a CPU, which is much slower, or a mean across several seeds. We
did neither. The range above comes from one pair of runs. This is enough to show that we cannot
resolve a difference of 0.01. It is not enough to be a confidence interval.

## Optimisation: what changed the number, and what did not

The full writeup is
[`results/pii-experiments/OPTIMISATION.md`](../results/pii-experiments/OPTIMISATION.md). The
automatic tables for each type are
[`COMPARISON.md`](../results/pii-experiments/COMPARISON.md).

There are seven configurations. Each one has one change from the configuration before it. We scored
all of them on **identical** evaluation sets, and a fingerprint verifies this:

| | gen | switched | real |
| --- | ---: | ---: | ---: |
| **A** shipped frames (control) | 0.8227 | 0.6230 | 0.6873 |
| **B** + more sentence frames | 0.8988 | 0.8451 | 0.6927 |
| **C** + numeric negatives | 0.9511 | 0.9370 | 0.6272 |
| **D** + larger Korean name pools | 0.9471 | **0.9687** | 0.5953 |
| **E** + real text ×3 | 0.9622 | 0.9381 | 0.7015 |
| **F** + prose negatives | 0.9286 | 0.7713 | **0.7076** |
| **G** real text ×6 | **0.9687** | **0.9745** | 0.7029 |
| **G again**, identical seed | 0.9863 | 0.9379 | **0.7246** |

### Read the last row first

That row is G, run again with an identical configuration and an identical seed. Training on MPS is
not reproducible, so the difference between those two rows is only non-determinism in the backend:
**0.018 on GEN, 0.037 on SWITCHED and 0.022 on REAL.**

This noise floor is larger than most of the improvements in the table. Against it, only two changes
survive:

| change | GEN | SWITCHED | is it real? |
| --- | ---: | ---: | --- |
| A → B, more sentence frames | +0.076 | +0.222 | **yes**, several times the range |
| B → C, negatives | +0.052 | +0.092 | **yes** |
| C → D → E → G | +0.011, +0.015, +0.007 | — | **no**, all inside the range |
| C → F, prose negatives | −0.022 | −0.166 | yes, a regression |

**And REAL never moved.** C and D are true regressions. Each configuration after them recovers to
0.70–0.72, against a start configuration of 0.6873. This is a net gain at the noise floor, or barely
above it. The full optimisation gave **GEN +0.13 and SWITCHED +0.31 on our own generator, and nothing
that we can show on real text.**

This is the dev-to-gen finding one level higher. An improvement to a synthetic generator mostly gives
performance on that synthetic generator. REAL is the only signal about true prose, it covers two of
the seven types, and it did not move.

The error bar comes from **one pair of runs**. This is enough to show that we cannot resolve a
difference of 0.01. It is not enough to be a confidence interval.

Three findings have more value than the numbers.

**A view of what is *not* an identifier was better than a view of more identifiers.** The diagnosis
was a dependence on the cue word, so the obvious correction was more frames. This includes frames
with no type cue at all, shared word for word across RRN, PHONE and CARD, so that only the structure
of the value can give a label. This did nothing for RRN: 0.453 → 0.444. The negatives took RRN to
**1.000 precision and 1.000 recall**. The added frames were not a waste: PER went 0.734 → 0.891, and
SWITCHED went 0.623 → 0.845. But the broken type needed the opposite kind of example from the example
that it did not have.

**Synthetic variety makes the result worse without real text to hold it.** Larger Korean name pools
(training saw only 8 given-name syllables) improved each synthetic set. But they pushed REAL to
0.5953, its worst value anywhere, and below the start configuration that we did not change. More real
text then took REAL to the best value of any run, *and* took GEN to its best value. The two were
never in conflict. They only looked like a conflict while the real text became weaker.

**One correction became unnecessary because of another correction, before we tested it.** We built
prose negatives for a specific measured failure: the model called 교육 an organisation in 34 held-out
sentences. When the prose negatives ran, real corpus sentences had already corrected the failure
better. On top of that correction, the prose negatives cost 0.034 on GEN and 0.166 on SWITCHED. They
ship off by default, and we record the negative result.

## What did not work, and the corrections

**The code initialised the classification head before it applied the seed.** The determinism probe
showed a difference that looked like a property of the backend. But the problem was ours.
`build_model()` initialises the classifier with random values, and `pin_seeds()` ran after it. This
left the single most important random draw of the run unpinned. We corrected this, then measured
again. The difference on MPS survived the correction, and this is how we know that the remaining
finding is real.

**The first full run stopped on a leakage check that was too coarse.** It marked three names in `gen`
as leaked from training. They did not come from our generator. They are real names in KLUE-NER, and
our generator made them independently, because Korean given names come from a small inventory. The
check now gives the source of the leakage: an overlap with our generator stops the run, and an
overlap with real corpus text is reported. The attractive correction — to delete the names in
conflict from `gen` — removes exactly the most frequent names from the held-out set, and it biases
that set toward the model.

**The redaction had no test.** It is the one output of Track 2 that a user sees. The substitution
goes from right to left for a reason that is easy to lose in a refactor: a placeholder is almost
never the same length as the entity that it replaces. So a substitution from left to right makes each
later span invalid as soon as the first substitution happens. A test now covers this.

**An edit to the generator between two runs made a comparison invalid with no message.** We put two
configurations in a queue, one after the other, and we changed the data code between them. The first
had already imported the old module and evaluated on 800 sentences. The second evaluated on 920.
Nothing in either output said this, and the two numbers stood next to each other and looked
controlled. `metrics.json` now records a sha256 and a count for each evaluation split, and the
comparison tool **refuses** to build a table if they do not match.

**A REAL score of 0.8176 was the model that read its own training data.** We scored the first shipped
model again on the new sets, and its REAL score was above each experiment and above its own reported
0.7142. `quarantine()` shuffles the list that it receives, so held-out slices from corpus loads of
different sizes are **not nested**. 375 of the 452 REAL rows — **83%** — were in the training set of
that model. This does not change the first reported 0.7142, because that run used one corpus size for
both the training and REAL. The training now records its corpus size next to the weights, and the
evaluation refuses to run if the sizes do not match.

No test found these two problems. A number that looked too good found both, and then a check
confirmed them. This is the argument for a sceptical read of a result even when it is good — and
especially when it is good.

## Known limitations

1. **The Korean given-name inventory is a construction, and not a distribution.** We could find no
   documented inventory. The model saw a narrower part of the name space than production gives. This
   is the largest known gap.
2. **We are both the author and the examiner of the code-switched set.** There is no public EN-KO
   code-switched NER benchmark. A good `switched` score is evidence about our generator.
3. **`real` covers only PER and ORG.** So it tells us nothing about the five types that are most
   important for PII, and its micro-F1 is not comparable with the micro-F1 of the synthetic sets.
4. **We never validated RRN, CARD, PHONE and ADDRESS against one real example.** This is a direct
   consequence of the exclusion of KDPII for contamination. If the hidden set shows that the model is
   weak on these types, this decision is the most probable cause.
5. **Inputs are sentences only.** There are no documents, no tables and no forms, and PII usually
   occurs in these.
6. **There is no adversarial input.** There are no spaced digits, no `at` for `@`, and no full-width
   forms.
7. **One seed, one run.** On MPS, a second run does not reproduce, and the measured range is
   **0.018 on `gen`, 0.037 on `switched` and 0.022 on `real`**. This is larger than several of the
   improvements from the optimisation. Read each number here at that resolution.
8. **`gen` is now a development set.** We read it many times and selected against it during the
   optimisation, so its 0.9711 is optimistic by construction. `test` exists for this reason, and it
   has [its own warnings](../results/pii-experiments/TEST-SET-DISCLOSURE.md).
9. **We selected the configurations at half scale.** We compared seven configurations at 10,000
   synthetic training examples, so that the sweep fits in an afternoon. The final model trained at
   20,000. This assumes that the order stays the same across the scale, and we did not verify it.

## Next steps

1. **More real text, and a better real evaluation.** This is now the limit. The full optimisation
   moved `real` by +0.021, against a noise floor of 0.022. `real` also covers only PER and ORG, so
   five of the seven types have no real-text evidence. A quarantine **by entity** instead of by row
   makes it a true test of generalisation.
2. **`ORG` on real prose, at 0.643.** This is the weakest part of the model, and the most obvious
   target.
3. **Several seeds for each configuration**, so that we can resolve a difference of 0.01. Each result
   here is one run.
4. **A threshold sweep and an operating point that gives more weight to recall**, reported as PR
   curves for each type.
5. **Find a real distribution of Korean given names.** We made the pool larger during the
   optimisation, but it went from one construction to a larger construction. And a larger pool
   *without* more real text made the real-text performance worse, which is itself a warning.
6. **Evaluate on documents**, and not on sentences.
7. Compare against `klue/roberta-base` on the Korean subset. This tests if the pre-split truly closed
   the boundary gap, and that assumption is still untested.

## Time and scope

The work took about one day of concentrated effort, after Track 3. The division is the true headline:
**the model is about 200 lines and trains in 27 minutes. Almost all of the other work went to the
data and the measurement.** We closed six research and decision tickets before we wrote one line of
the tagger: the survey of the corpus licences, the Korean format specifications, the choice of the
encoder and the span-alignment recipe, the entity schema, the evaluation protocol, and an end-to-end
proof of the pipeline.

That ratio is the point, and not an apology for it. Three problems could have made this task invalid
with no visible symptom: NFKC that moves the offsets, particles that make a Korean span impossible to
represent, and a held-out set that shares its generator with training. All three are problems of data
and measurement. Assertions found two of them, and inspection did not.

A second day went to the optimisation, and it has the same shape. We trained and compared seven
configurations. The *measurement* work was more important than any single configuration: the
three-way split, the evaluation fingerprints, the guard on the corpus quarantine, and the replicate
run that gave an error bar. Two of the seven improvements are real. The other improvements are inside
the noise, and to find this out, we had to build the thing that can see the difference.

**Compute:** one full-scale training run of 28 minutes and one of 43 minutes, nine runs at a reduced
scale, three baseline runs of about 12 minutes, and a few smoke runs of two minutes. We discarded two
runs: one stopped at the leakage check, and an evaluation-set change between two queued runs made the
other invalid.

### Scope reductions

We state these here. We do not leave them for a reader to find.

1. **We publish the trained weights to the Hub. We do not commit them to git.** A full fine-tune is
   one safetensors file of 1.1 GB, and GitHub refuses a file of more than 100 MB. So a file in the
   repository needs Git LFS and a paid data pack at this size. We publish the artifact at
   [`noczero/pii-xlmr-bilingual`](https://huggingface.co/noczero/pii-xlmr-bilingual). The one command
   that runs it on new text is `scripts/redact_text.sh --text "…"`. It gets the weights one time,
   then calls `scripts/redact.py`. `redact.py` still sets `HF_HUB_OFFLINE` before it imports
   transformers, so the inference itself makes no network call. `scripts/train_pii.py` makes the same
   weights again in about 28 minutes, for a person who prefers not to trust a download. *This item
   first read "the trained weights are not committed … the one acceptance criterion not met as
   written". We correct it here, and we do not delete it.*
2. **There is no threshold sweep, and the operating point is balanced F1.** As we argue above, a
   production redaction tool must sit nearer to recall. We deliberately selected a report against the
   graded metric. But this means that the shipped balance of precision and recall is not the balance
   that this tool must have.
3. **One seed, one run, and no confidence intervals.** And on MPS, a second run does not reproduce
   exactly.
4. **We never validated RRN, CARD, PHONE and ADDRESS against one real example.** This is a direct
   consequence of the exclusion of KDPII for contamination. The `gen` scores for these types are the
   weakest in the report. And no real-data check is available to tell us if the cause is the narrow
   generator or the model.
5. **We did not test the pre-split assumption against its alternative.** The plan was to train
   `klue/roberta-base` on the Korean subset for one epoch and compare. This decides if the pre-split
   truly closed the boundary problem of XLM-R. We did not run it. The full dev-to-gen gap is in
   Korean, so this is the comparison with the most value.
6. **We corrected one constraint, then measured again.** Two scaffolds for each type was the limit on
   Korean generalisation. The inventory is now ten for each type, with negatives, and `gen` went from
   0.8126 to 0.9711. But we did *not* correct the constraint that replaced it: the real-text
   performance, which moved by 0.021 against a noise floor of 0.022.
7. **We keep the larger name pools, but we cannot show their value.** Alone, they were inside the
   noise on `gen`, and they made `real` worse. We keep them because training otherwise sees 8
   given-name syllables, and the data card names this as the largest gap in the dataset. This is a
   judgement about a recorded weakness. It is not a measured improvement, and we mark it as such.

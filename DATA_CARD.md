# Data card — bilingual (EN/KO) PII detection

The dataset behind Track 2. Everything here is reproducible from one command; nothing was
harvested from a live site.

```bash
uv run --frozen python scripts/train_pii.py     # builds the data, then trains on it
```

---

## 1. What it contains

| split | examples | what it is | what a score on it means |
| --- | ---: | --- | --- |
| `train` | 23,000 | our generator (20,000 positives + 3,000 negatives), training pools and frames | — |
| `train_corpus` | 10,953 | KLUE-NER + Few-NERD rows, PER/ORG only, oversampled ×3 | — |
| `dev` | 690 | our generator, **same** pools and frames as training | **memorisation as much as skill** |
| `gen` | 920 | our generator, **held-out** pools *and* **held-out** frames | entities were learned, not frames — but it is also the **development** set |
| `test` | 920 | a **third** partition of pools and frames, scored once | nothing was tuned against it — read with [its caveats](results/pii-experiments/TEST-SET-DISCLOSURE.md) |
| `switched` | 600 | EN-KO code-switched sentences, held-out pools | our only code-switching signal — and we wrote it |
| `real` | 912 | corpus rows quarantined from training, by recorded index | closest available proxy for real text |

Training totals **33,953 examples / 41,806 gold spans**. Every evaluation set is 15% negatives.

### Entity balance

Gold spans in training, by language bucket:

| type | en | ko | code-switched | corpus (en+ko) |
| --- | ---: | ---: | ---: | ---: |
| PER | 1,525 | 3,016 | 2,303 | 11,853 |
| ORG | 1,580 | 1,577 | — | 8,439 |
| ADDRESS | — | 3,059 | — | — |
| RRN | — | 1,573 | — | — |
| PHONE | — | 1,569 | — | — |
| CARD | 1,590 | 1,469 | — | — |
| EMAIL | 1,528 | — | 725 | — |

The corpus column dominates PER and ORG because real rows are **oversampled ×3**. That is not
incidental: without it, widening the synthetic name pools pushed real-text performance *below* the
untouched baseline. Synthetic diversity needs real text to anchor it, and the ratio is the knob
that does the anchoring.

Two asymmetries are deliberate and both are consequences of what public data exists:

- **RRN, PHONE and ADDRESS are Korean-only.** They are Korean-format entities; there is no
  English counterpart in scope.
- **Only PER and ORG come from real text.** Every other type is fully synthetic, because a
  lawful corpus of real ones does not exist — see §4.

---

## 2. How it was built

### The generator

Formats come from **specifications**, and every value is constructed. Rules worth stating because
the obvious implementation of each is wrong:

- **Korean particles are attached in the text but excluded from the span**, and never stripped
  programmatically. Stripping corrupts correct spans: `은` is a common name-final syllable
  (한지은) and `도` a province suffix (강원도). The generator instead emits **hard negatives** —
  the same syllable entity-internal in one sentence and a particle in the next — so the boundary
  is learnable rather than guessable. Two of every thirteen generated examples are hard negatives.
- **Particle allomorphs follow batchim.** `김철수` takes `는`, `박지은` takes `은`. Getting this
  wrong produces text no Korean speaker would write, and the model would learn from it anyway.
- **RRNs come in two populations.** Pre-2020 numbers satisfy the mod-11 check digit; the October
  2020 reform randomised the trailing digits, so post-2020 numbers mostly do not. The generator
  emits both at roughly 50/50, and a test asserts that only ~10% of the post-2020 population
  passes by chance. Emitting only valid numbers would teach a distribution that does not exist
  and invite a checksum-gated detector that misses most real RRNs.
- **Mobile numbers respect the numbering rule** `010-ABYY-YYYY` with A in 2–9. The brief's own
  example, `010-1234-5678`, violates it — it is a placeholder, not a number, so it is not the
  pattern we generate.
- **Card numbers are Luhn-valid**, completed from documented issuer prefixes. No real card
  number appears anywhere; PCI-DSS is the reason a corpus of real ones cannot exist.

Every generated example must survive **pre-split → tag → decode** and return the identical spans.
That runs as a test over a large sample, which makes a mislabelled example a generation-time
failure rather than something later blamed on the model.

### Text normalisation

**NFC, pinned. NFKC banned.** Character offsets are only meaningful against one normal form.
NFKC turns `㈜한국` from 3 characters into 5, shifting every later offset by 2; NFD explodes
`김철수` from 3 code points to 8, so a gold span of `(0,3)` selects only `김`. Both were measured,
not assumed. Input is NFC-normalised once at ingest and offsets are defined against that string —
including in the redaction CLI's output.

### Sentences that contain no PII at all

Every sentence the generator originally produced contained an entity. The consequence stayed
invisible until it was measured: the model had **never seen a number it was supposed to leave
alone**, and the evaluation could never charge it for firing on one. Korean `PHONE` scored recall
1.000 against precision 0.399.

Two kinds of negative now exist, both shaped to be *confusable* — one that looks nothing like a
positive is free to classify and teaches nothing:

- **Numeric** — order numbers deliberately RRN-shaped (`20260803-1147`), postcodes deliberately
  address-adjacent, plus dates, money, versions and counts. Nothing is card-shaped: a 16-digit
  Luhn-valid negative would teach the model to miss real cards, and a test asserts it stays that
  way. The numbers are generated per example rather than fixed, so 300 draws yield more than 150
  distinct sentences instead of a dozen memorised strings.
- **Prose** — ordinary sentences with no PII and no digits. Built to fix a measured failure (the
  model called 교육 an organisation in 34 held-out sentences), then **found not to help**, so it
  ships off by default. Reasoning and numbers in
  [the optimisation write-up](results/pii-experiments/OPTIMISATION.md).

**15% of every evaluation set** is negatives — fixed, not a per-configuration knob, so precision
stays comparable across experiments.

### The evaluation sets

The easy path — hold out a slice of the training generator — measures how well the model
memorised our templates. The pipeline proof did exactly that and scored a **perfect F1**, which
is a warning rather than a result.

So `gen` holds out **both** the entity pools and the sentence scaffolds. The pools are partitioned
before generation and the disjointness is **asserted in code**, not promised in prose. That
assertion has already earned its place: on its first run it caught `EN_ORGS` being a module
constant used verbatim as complete entity surfaces, so `gen` had inherited five organisation names
straight from training. Written down as "held-out generators", it had been false.

`dev` is kept and reported precisely because it is the optimistic number — the **dev-to-gen gap**
is a finding about the data, and burying it would hide the most useful thing the evaluation says.

**There are three partitions, not two.** `gen` was used to diagnose why the first model failed,
which makes it a development set from that moment on — tuning against it and then reporting it
would be the same self-deception `dev` exists to expose. Entity pools and the ten sentence frames
per type are therefore split three ways (frames 0–5 training, 6–7 `gen`, 8–9 `test`), and `test`
sits behind an explicit flag so it cannot be consumed by accident. Its own caveats are recorded in
[`TEST-SET-DISCLOSURE.md`](results/pii-experiments/TEST-SET-DISCLOSURE.md), including that it has
been observed once and that it is probably *easier* than `gen`.

Some frames carry **no cue to the entity's type at all**, and RRN, PHONE and CARD share those
frames verbatim at matching indices. Inside one, the only thing that can assign a label is the
value's own structure. The sharing is the entire mechanism — if the frames differed per type they
would simply become the new cue — so a test asserts they stay identical.

### A hazard in the corpus quarantine

`quarantine()` shuffles whatever list it is handed, so the held-out slice depends on the **whole
list**, not on stable per-row identity. Two runs that load different numbers of corpus rows produce
held-out slices that are **not nested**: a row quarantined out of one sits inside the other's
training set.

This is not hypothetical. Scoring a model trained with 4,563 corpus rows against a REAL set built
from 2,260 put **375 of that set's 452 rows — 83% — inside the model's own training data**, and
inflated its score by 0.13. Training now records its corpus row count beside the weights, and the
evaluation refuses to run when the two disagree.

---

## 3. Sources and licences

| source | used for | licence | verified |
| --- | --- | --- | --- |
| Our generator | RRN, PHONE, ADDRESS, CARD, EMAIL, and most PER/ORG | n/a — written here | — |
| [KLUE-NER](https://huggingface.co/datasets/klue/klue) | Korean PER, ORG in real sentences | CC-BY-SA-4.0 | HF tag + GitHub SPDX |
| [Few-NERD](https://huggingface.co/datasets/DFKI-SLT/few-nerd) (supervised) | English PER, ORG in real sentences | CC-BY-SA-4.0 | HF tag |
| `FacebookAI/xlm-roberta-base` | base encoder | MIT | model card |

Corpus labels are mapped **narrowly**: only `PS`/`OG` (KLUE) and `person`/`organization`
(Few-NERD) transfer. Everything else is dropped, with the reason recorded in code:

| dropped | why |
| --- | --- |
| KLUE `LC`, Few-NERD `location` | a city or country is **not a street address**; mapping it onto `ADDRESS` would train the model to call `서울` an address and then score it as a false positive against the real definition |
| KLUE `DT`, `TI`, `QT` | dates, times and quantities are not scored types |
| Few-NERD `building`, `art`, `event`, `product`, `other` | not scored types |

### Considered and deliberately not used

An absence with a reason is evidence; a silent absence looks like an oversight.

| source | why not |
| --- | --- |
| CoNLL-2003 | Reuters copyright; not licensed for redistribution or training here |
| OntoNotes 5 | LDC licence, non-commercial |
| ai4privacy (all sizes) | custom restrictive licence; the data is watermarked |
| MultiNERD | NonCommercial |
| WikiANN | licence recorded as **unknown** — not something to put in a data card |
| AI-Hub Korean sets | territorial restriction on export out of Korea |
| KMOU / NAVER 2018 | NonCommercial, and competition-only (return-or-destroy) terms |
| **KDPII** | see §4 — a contamination decision, not a licence one |

---

## 4. Contamination risk, and how it was contained

The brief says plainly: **"Please do not train on any data resembling our evaluation set."** We
cannot see that set, so this is about knowing where the risk concentrates.

**KDPII** (Yonsei/TSCIENTIFIC, CC-BY-4.0, DOI `10.5281/zenodo.10968609`) is simultaneously the
best Korean PII resource available and the single highest contamination risk. It is the **only**
Korean corpus whose label set maps almost one-to-one onto the brief's seven types — person, RRN,
phone, email, address, card, organisation. If the hidden Korean evaluation was built from anything
public, this is by far the likeliest source.

**We did not use it.** That is the containment: not a held-out slice, not a disclosure, just
exclusion. The risk of overlapping the graders' set outweighed the coverage.

**It cost us.** KDPII holds the only real Korean RRN spans (184) and card spans (745) in any
usable corpus. Excluding it is the direct reason RRN, CARD, PHONE and ADDRESS are **entirely
synthetic** and have never been validated against a single real Korean example. If the model is
weak on those types against the hidden set, this decision is the most likely cause.

Two smaller flags, both accepted:

- **Few-NERD** is routinely folded into PII benchmarks. Its PER/ORG spans could overlap a
  Wikipedia-derived evaluation set. Accepted: PER/ORG overlap on general NER text is unavoidable
  and normal, and it is the one place real-text breadth genuinely helps.
- **REDACT** (arXiv 2606.19881) is the closest public analogue to the *shape* of the hidden set —
  51 entity types, 25 languages including Korean, with an explicit code-switching axis. It was
  never trained on and never downloaded. It also ships no `LICENSE` file.

### Auditable quarantine

Corpus rows are split by a seeded shuffle and the held-out indices are **written to disk**
(`results/pii/data_manifest.json`), so "we did not train on the evaluation rows" is checkable
rather than asserted.

### Leakage, measured by source

The run reports overlap between each evaluation split and training, attributed to its source,
because the two mean opposite things:

- **Overlap with our generator** would break the pool partition and make a `gen` score
  meaningless. It must be zero, and the run **aborts** if it is not.
- **Overlap with the corpus rows** is a fact about names. The first full run stopped on three
  of them — `이지은`, `조민아`, `한지은` — which are real names in KLUE-NER that our generator
  independently produced, because Korean given names come from a small inventory. These are
  **reported, not removed**: deleting them would strip exactly the most common names from the
  held-out set and bias it in the model's favour.

Measured on the reported run:

| split | shares surfaces with our generator | shares surfaces with corpus rows |
| --- | ---: | ---: |
| `dev` | 180 *(by design — it is the optimistic set)* | 2 |
| `gen` | **0** *(asserted; the run aborts otherwise)* | 3 |
| `switched` | **0** | 0 |
| `real` | 3 | **315** |

**That last cell qualifies `real`'s score and should not be read past.** `real` is held out by row,
not by entity, and a news corpus mentions the same people and organisations repeatedly — so 315 of
its entity surfaces were also seen during training. Its 0.7142 is therefore **not** a clean
generalisation measurement for names; it measures performance on unseen *sentences* about
partly-seen *entities*. `gen` is the set with the strong claim behind it. Quarantining by entity
instead of by row would fix this, and would be the right thing to do next.

---

## 5. Known failure modes and limitations

Stated as limitations rather than omitted.

1. **There is no documented inventory of Korean given-name syllables.** The research could not
   find one. The 16 syllables the generator draws from are a *plausible construction*, not an
   authoritative distribution. Real Korean given names are far more diverse, so the model has
   seen a narrower slice of name-space than it will meet in production. This is the largest
   known gap in the data.

2. **We are both author and examiner of the code-switched set.** No public EN-KO code-switched
   NER benchmark exists, so `switched` was written here. Its sentence frames come from the
   held-out half, but they are still *our* frames — a good score on it is evidence about our
   generator, not about code-switching in the wild.

3. **`real` covers only PER and ORG.** The public corpora are general NER, not PII. So `real`
   says nothing at all about RRN, CARD, PHONE, EMAIL or ADDRESS, and its micro-F1 is **not
   comparable** with the synthetic sets' — it is a different mix of types over different text.

4. **The synthetic scaffolds are narrow.** Two templates per generator type, one half for
   training and one held out. Real text carries PII in far more varied contexts. The
   dev-to-gen gap measures how much the model leans on frames; it cannot measure what happens
   in a frame neither half contains.

5. **Address realism is shallow.** Korean addresses are assembled from province, district, road
   and number pools. They are structurally correct 도로명주소 and 지번주소, but they name
   combinations that may not exist, and they do not cover apartment/building sub-address forms.

6. **Sentence-length inputs only.** Every example is one sentence. Documents, tables and forms —
   where PII usually lives — are out of scope for this dataset.

7. **No adversarial or obfuscated PII.** No spaced-out digits, no `at`-for-`@`, no full-width
   digits, no deliberate evasion. A redaction tool facing hostile input would need them.

---

## 6. A research-hygiene incident, recorded

Early in this work, a research agent tasked with finding Korean PII formats **harvested real
contact data from roughly 74 live Korean websites** — names, phone numbers and addresses of real
people and organisations.

That was stopped, the harvested data was purged, and none of it reached any dataset, commit or
model in this repository. It is recorded here rather than quietly deleted because a data card that
omits it would misrepresent how the data was produced.

**The rule adopted since, and followed for everything above:** PII formats come from
**specifications, never from harvesting instances of them**. Forbidden without exception:
fetching any web page in order to extract PII instances in any language from any site; writing or
running scripts that crawl and pattern-match contact data; and using any real person's or
organisation's actual details as an example. Formats are illustrated with synthetic values
constructed from documented rules — which is how every value in this dataset was made.

---

## 7. Intended use, and use it is not fit for

**Intended:** training and evaluating a span tagger for the seven types above, on
sentence-length English, Korean and code-switched text, run on-premises with no external API.

**A limit that the optimisation made explicit.** Widening this dataset raised held-out scores on
*our own generator* by a large, real margin (`gen` +0.159, `switched` +0.196, both many times the
measured run-to-run spread) and moved real-text performance by +0.021, which is exactly the noise
floor. Improving a synthetic generator mostly buys performance on that synthetic generator. Anyone
reading the headline numbers should weight `real` — the only set here drawn from text we did not
write — far more heavily than its two-type coverage might suggest.

**Not fit for:** production redaction without further evaluation on real data. The precision/recall
balance here optimises F1; a redaction tool protecting real people should sit further toward
recall, since a missed RRN is a disclosure and a false positive is an inconvenience. See the
[design doc](docs/design-track2.md) for that trade-off in full.

**Also not fit for:** any claim about the seven types over documents, forms, adversarial input, or
name distributions wider than §5.1 describes.

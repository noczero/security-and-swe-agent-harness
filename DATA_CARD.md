# Data card — bilingual (EN/KO) PII detection

This is the dataset behind Track 2. One command makes all of it again. We harvested nothing from a
live site.

```bash
uv run --frozen python scripts/train_pii.py     # builds the data, then trains on it
```

---

## 1. What it contains

| split | examples | what it is | what a score on it means |
| --- | ---: | --- | --- |
| `train` | 23,000 | our generator (20,000 positives and 3,000 negatives), with the training pools and frames | — |
| `train_corpus` | 10,953 | KLUE-NER and Few-NERD rows, PER and ORG only, at 3 times the sample rate | — |
| `dev` | 690 | our generator, with the **same** pools and frames as training | **memorisation as much as skill** |
| `gen` | 920 | our generator, with **held-out** pools *and* **held-out** frames | the model learned the entities, and not the frames. But this is also the **development** set |
| `test` | 920 | a **third** partition of the pools and frames, scored one time | we tuned nothing against it. Read it with [its warnings](results/pii-experiments/TEST-SET-DISCLOSURE.md) |
| `switched` | 600 | EN-KO code-switched sentences, with held-out pools | our only signal about code-switching. And we wrote it |
| `real` | 912 | corpus rows that we kept out of training, by a recorded index | the best available substitute for real text |

The training totals are **33,953 examples and 41,806 gold spans**. Each evaluation set is 15%
negatives.

### Entity balance

These are the gold spans in training, for each language bucket:

| type | en | ko | code-switched | corpus (en+ko) |
| --- | ---: | ---: | ---: | ---: |
| PER | 1,525 | 3,016 | 2,303 | 11,853 |
| ORG | 1,580 | 1,577 | — | 8,439 |
| ADDRESS | — | 3,059 | — | — |
| RRN | — | 1,573 | — | — |
| PHONE | — | 1,569 | — | — |
| CARD | 1,590 | 1,469 | — | — |
| EMAIL | 1,528 | — | 725 | — |

The corpus column is the largest for PER and ORG, because we sample the real rows at **3 times** the
rate. This is deliberate. Without it, larger synthetic name pools pushed the real-text performance
*below* the baseline that we did not change. Synthetic variety needs real text to hold it, and this
ratio is the control that does that.

Two asymmetries are deliberate, and both are consequences of the public data that exists:

- **RRN, PHONE and ADDRESS are Korean only.** They are entities with a Korean format. There is no
  English equivalent in the scope.
- **Only PER and ORG come from real text.** Each other type is fully synthetic, because a lawful
  corpus of real examples does not exist. See §5.

---

## 2. What the rows look like

Everything below is real output. It is not an illustration. You can make it again at any time:

```bash
uv run --frozen python scripts/show_examples.py            # generated rows + the encoding
uv run --frozen python scripts/show_examples.py --corpus   # also fetch real corpus rows
```

### Training positives — our generator

Each row is one sentence with exact character offsets. Note that a Korean span **stops before the
particle**: `원훈해는` is a name and a topic particle, and the gold span is the three characters.

| generated text | gold |
| --- | --- |
| `원훈해는 내일 출장을 갑니다` | `PER='원훈해'` @0:3 |
| `주민등록번호 080102-2317113 확인 부탁드립니다` | `RRN='080102-2317113'` @7:21 |
| `다음 정보를 확인해 주세요: 831220-2816742` | `RRN='831220-2816742'` @16:30 |
| `긴급 시 010-9334-7217 전화하세요` | `PHONE='010-9334-7217'` @5:18 |
| `사무실이 충청북도 청주시 삼성동 725-33에 이전했습니다` | `ADDRESS='충청북도 청주시 삼성동 725-33'` @5:24 |
| `카드번호 5514-5061-2310-0772 입력해 주세요` | `CARD='5514-5061-2310-0772'` @5:24 |
| `동양건설 대학교 신규 계약을 체결했습니다` | `ORG='동양건설 대학교'` @0:8 |
| `Add anna5@example.org to the distribution list` | `EMAIL='anna5@example.org'` @4:21 |
| `The reviewer assigned was Peter Brown last week` | `PER='Peter Brown'` @26:37 |
| `책임자 김호연이 Sarah Lewis 확인했습니다` | `PER='김호연'` @4:7 · `PER='Sarah Lewis'` @9:20 |
| `정지은은 보고서를 읽었습니다` | `PER='정지은'` @0:3 — **hard negative** |

The last row is the reason for the full particle design. `정지은` ends with the syllable `은`, and the
topic particle is *also* `은`. So the sentence is `정지은` and `은`. A model that learned "remove a
final 은" is wrong here. A model that learned "keep it" is wrong on `김철수는`. Both occur in
training, so the model must learn the boundary. It cannot guess it.

Rows two and three show the same entity type in a frame **with a cue** and in a frame that is
**independent of the type**. The second frame carries no hint at all, and RRN, PHONE and CARD all
share that exact sentence. So only the structure of the digits can give the label.

### Training negatives — no PII

| generated text | gold |
| --- | --- |
| `주문번호 20260116-5856 로 접수되었습니다` | *(none)* |
| `Order 20260120-1226 was received today` | *(none)* |
| `총 결제 금액은 7,456,255원입니다` | *(none)* |
| `회의는 2026년 5월 12일 17시 입니다` | *(none)* |
| `버전 5.40.139 로 업데이트했습니다` | *(none)* |

The order numbers deliberately have the shape of an RRN: eight digits, a hyphen and four more
digits. Before these examples existed, the model gave the label RRN to exactly this kind of string.

### Held-out sets — different pools *and* different frames

These use the same generators, but they take a different third of each entity pool and a different
group of sentence frames:

| set | generated text | gold |
| --- | --- | --- |
| `gen` | `이은은은 교육을 이수했습니다` | `PER='이은은'` |
| `gen` | `주민등록번호란에 271210-1565689 기입했습니다` | `RRN='271210-1565689'` |
| `gen` | `발주처는 Acme Corp 입니다` | `ORG='Acme Corp'` |
| `test` | `한희진은 프로젝트를 맡았습니다` | `PER='한희진'` |
| `test` | `본인 확인용 주민번호 470404-3611229 제출합니다` | `RRN='470404-3611229'` |

Nothing in these sentences occurs in training. The names do not, and the frames do not. `이은은은` is
the hard-negative case again, in the held-out pool: a name of three syllables that ends with `은`,
with the topic particle `은` after it.

`gen` and `test` also share nothing with **each other**. They have different thirds of the pools,
different frames and different random streams, so even the generated identifiers are different. A
test asserts this.

### Real corpus rows

| source | text | gold |
| --- | --- | --- |
| KLUE-NER | `이번 만남을 토대로 삼성물산 건설부문 대학생기자단 3기는…` | `ORG='삼성물산 건설부문 대학생기자단'` |
| KLUE-NER | `팀 조연들의 탁월한 연기와 홍금보의 녹슬지않은 관록의 무술!` | `PER='홍금보'` |
| Few-NERD | `It starred Hicks 's wife , Ellaline Terriss and Edmund Payne .` | `PER='Hicks'` · `PER='Ellaline Terriss'` · `PER='Edmund Payne'` |
| Few-NERD | `Pakistani scientists and engineers ' working at IAEA became aware…` | `ORG='IAEA'` |

These are the only rows in the dataset with the names of real people. They come from public NER
corpora with permissive licences. We collected none of them. See §7.

### What the model receives

A sentence becomes two things: a list of **tagging units** with BIO tags, then subword ids. Only the
*first* subword of each unit is supervised.

```
raw text : 김철수는 010-2345-6789 로 연락 주세요
gold     : PER @0:3   PHONE @5:18

step 1 — pre-split into units, one per Hangul syllable
  units : ['김','철','수','는','010','-','2345','-','6789','로','연','락','주','세','요']
  BIO   : ['B-PER','I-PER','I-PER','O','B-PHONE','I-PHONE','I-PHONE','I-PHONE','I-PHONE','O',…]

step 2 — tokenize the units; supervise the first subword of each, ignore the rest
  subword    input_id  label_id  label
  <s>               0      -100  (ignored)
  ▁김           8237         1  B-PER
  ▁철          76433         2  I-PER
  ▁수           1020         2  I-PER
  ▁                6         0  O          <- the unit '는', labelled O
  는             769      -100  (ignored)
  ▁                6         5  B-PHONE    <- the unit '010'
  010          76327      -100  (ignored)
  ▁-              20         6  I-PHONE
  …
```

This makes two items visible. **The particle `는` has its own unit, with the tag `O`.** This is
possible only because of the syllable pre-split. Without the pre-split, SentencePiece merges `수는`
into one token, and the correct span cannot be expressed.

Also, the labels frequently sit on a single `▁`, because SentencePiece writes one for the space
before a unit. This does no harm here, because the labels are on *units*. But it is exactly why we
never trust the tokenizer offsets: in our tests, a read of the spans from `return_offsets_mapping`
scored a known-correct model 0 of 6.

## 3. How we built it

### The generator

The formats come from **specifications**, and we construct each value. These rules are important,
because the obvious implementation of each one is wrong:

- **A Korean particle attaches in the text, but the span excludes it.** We never remove a particle
  with code. Removal corrupts correct spans: `은` is a frequent final syllable in a name (한지은),
  and `도` is a province suffix (강원도). Instead, the generator writes **hard negatives**: the same
  syllable inside an entity in one sentence, and as a particle in the next. So the model can learn
  the boundary instead of a guess. Two of each thirteen generated examples are hard negatives.
- **The particle allomorph follows the batchim.** `김철수` takes `는`, and `박지은` takes `은`. An
  error here makes text that no Korean speaker writes, and the model learns from it anyway.
- **There are two populations of RRN.** A number from before 2020 satisfies the mod-11 check digit.
  The reform of October 2020 made the final digits random, so most numbers after 2020 do not. The
  generator writes both at about 50/50, and a test asserts that only about 10% of the population
  after 2020 passes by chance. If we write only valid numbers, we teach a distribution that does not
  exist, and we invite a detector with a checksum gate that misses most real RRNs.
- **A mobile number obeys the numbering rule** `010-ABYY-YYYY`, with A in the range 2–9. The example
  in the brief, `010-1234-5678`, does not obey the rule. It is a placeholder and not a number, so it
  is not the pattern that we generate.
- **A card number is valid under Luhn**, and we complete it from documented issuer prefixes. No real
  card number occurs anywhere. PCI-DSS is the reason that a corpus of real card numbers cannot
  exist.

Each generated example must survive **pre-split → tag → decode** and give the identical spans. This
runs as a test over a large sample. So an example with an incorrect label is a failure at generation
time. It is not a problem that we give to the model later.

### Text normalisation

**NFC, pinned. NFKC is not permitted.** A character offset has a meaning against one normal form
only. NFKC changes `㈜한국` from 3 characters to 5, and moves each later offset by 2. NFD changes
`김철수` from 3 code points to 8, so a gold span of `(0,3)` selects only `김`. We measured both. We
did not assume them. We normalise the input to NFC one time when it enters, and we define the offsets
against that string. This includes the output of the redaction CLI.

### Sentences with no PII

Each sentence that the generator first made contained an entity. The consequence stayed invisible
until we measured it: the model had **never seen a number that it must not touch**, and the
evaluation could never charge it for a detection on one. Korean `PHONE` scored a recall of 1.000
against a precision of 0.399.

Two kinds of negative now exist. Both have a shape that is *confusable*, because a negative that
looks nothing like a positive is easy to classify and teaches nothing:

- **Numeric.** Order numbers deliberately have the shape of an RRN (`20260803-1147`), and postcodes
  are deliberately near to an address. There are also dates, money, versions and counts. Nothing has
  the shape of a card: a negative of 16 digits that is valid under Luhn teaches the model to miss a
  real card, and a test asserts that this stays true. We generate the numbers for each example
  instead of a fixed list, so 300 draws give more than 150 different sentences, and not a dozen
  memorised strings.
- **Prose.** Ordinary sentences with no PII and no digits. We built these to correct a measured
  failure: the model called 교육 an organisation in 34 held-out sentences. Then we **found that they
  do not help**, so they ship off by default. [The optimisation
  writeup](results/pii-experiments/OPTIMISATION.md) gives the reasoning and the numbers.

**15% of each evaluation set** is negatives. This is fixed, and it is not a control for each
configuration, so the precision stays comparable across the experiments.

### The evaluation sets

The easy method is to hold out a slice of the training generator. This measures how well the model
memorised our templates. The proof of the pipeline did exactly this and scored a **perfect F1**. That
is a warning, and not a result.

So `gen` holds out **both** the entity pools and the sentence scaffolds. We partition the pools
before generation, and the code **asserts** that they do not intersect. Prose does not promise it.
That assertion has already shown its value. On its first run it found that `EN_ORGS` was a module
constant in use word for word as complete entity surfaces, so `gen` had five organisation names
directly from training. We had written "held-out generators", and it was false.

We keep `dev` and report it exactly because it is the optimistic number. The **dev-to-gen gap** is a
finding about the data, and to hide the gap removes the most useful statement that the evaluation
makes.

**There are three partitions, and not two.** We used `gen` to diagnose the failure of the first
model, and this makes it a development set from that time. To tune against it and then report it is
the same self-deception that `dev` exists to show. So we divide the entity pools and the ten sentence
frames for each type three ways (frames 0–5 for training, 6–7 for `gen`, and 8–9 for `test`). `test`
is behind an explicit flag, so we cannot use it by accident.
[`TEST-SET-DISCLOSURE.md`](results/pii-experiments/TEST-SET-DISCLOSURE.md) records its own warnings:
that we observed it one time, and that it is probably *less difficult* than `gen`.

Some frames carry **no cue at all to the type of the entity**, and RRN, PHONE and CARD share those
frames word for word at the same indices. Inside such a frame, only the structure of the value can
give a label. This sharing is the full mechanism. If the frames were different for each type, they
become the new cue. So a test asserts that they stay identical.

### A hazard in the corpus quarantine

`quarantine()` shuffles the list that it receives. So the held-out slice depends on the **full
list**, and not on a stable identity for each row. Two runs that load different numbers of corpus
rows give held-out slices that are **not nested**: a row that one run quarantines is inside the
training set of the other run.

This is not hypothetical. We scored a model that trained with 4,563 corpus rows against a REAL set
built from 2,260 rows. This put **375 of the 452 rows of that set — 83% — inside the training data of
the model**, and it increased the score by 0.13. The training now records its count of corpus rows
next to the weights, and the evaluation refuses to run if the two counts do not agree.

---

## 4. Sources and licences

| source | used for | licence | verified |
| --- | --- | --- | --- |
| Our generator | RRN, PHONE, ADDRESS, CARD, EMAIL, and most PER and ORG | not applicable. We wrote it here | — |
| [KLUE-NER](https://huggingface.co/datasets/klue/klue) | Korean PER and ORG in real sentences | CC-BY-SA-4.0 | HF tag and GitHub SPDX |
| [Few-NERD](https://huggingface.co/datasets/DFKI-SLT/few-nerd) (supervised) | English PER and ORG in real sentences | CC-BY-SA-4.0 | HF tag |
| `FacebookAI/xlm-roberta-base` | the base encoder | MIT | model card |

We map the corpus labels **narrowly**. Only `PS` and `OG` (KLUE) and `person` and `organization`
(Few-NERD) transfer. We drop each other label, and the code records the reason:

| dropped | why |
| --- | --- |
| KLUE `LC`, Few-NERD `location` | a city or a country is **not a street address**. A map onto `ADDRESS` trains the model to call `서울` an address, and then the real definition scores it as a false positive |
| KLUE `DT`, `TI`, `QT` | dates, times and quantities are not scored types |
| Few-NERD `building`, `art`, `event`, `product`, `other` | not scored types |

### Examined, and deliberately not used

An absence with a reason is evidence. An absence with no record looks like an error.

| source | why we refused it |
| --- | --- |
| CoNLL-2003 | Reuters copyright. The licence does not permit redistribution or training here |
| OntoNotes 5 | LDC licence, non-commercial |
| ai4privacy (all sizes) | A custom restrictive licence. The data has a watermark |
| MultiNERD | NonCommercial |
| WikiANN | The licence is recorded as **unknown**. We must not put this in a data card |
| AI-Hub Korean sets | A territorial restriction on export out of Korea |
| KMOU / NAVER 2018 | NonCommercial, and competition-only terms (return or destroy) |
| **KDPII** | See §5. This is a decision about contamination, and not about a licence |

---

## 5. Contamination risk, and how we contained it

The brief says plainly: **"Please do not train on any data resembling our evaluation set."** We
cannot see that set, so this is about knowledge of where the risk concentrates.

**KDPII** (Yonsei/TSCIENTIFIC, CC-BY-4.0, DOI `10.5281/zenodo.10968609`) is at the same time the best
Korean PII resource available and the highest single contamination risk. It is the **only** Korean
corpus whose label set maps almost one to one onto the seven types of the brief: person, RRN, phone,
email, address, card and organisation. If the hidden Korean evaluation came from public data, this is
by far the most probable source.

**We did not use it.** That is the containment. It is not a held-out slice, and it is not a
disclosure. It is exclusion. The risk of an overlap with the set of the graders is larger than the
value of the coverage.

**This cost us.** KDPII holds the only real Korean RRN spans (184) and card spans (745) in any usable
corpus. Its exclusion is the direct reason that RRN, CARD, PHONE and ADDRESS are **fully synthetic**,
and that we never validated them against one real Korean example. If the model is weak on these types
against the hidden set, this decision is the most probable cause.

Two smaller items, and we accept both:

- **Few-NERD** frequently goes into a PII benchmark. Its PER and ORG spans can overlap an evaluation
  set that comes from Wikipedia. We accept this: an overlap of PER and ORG on general NER text
  cannot be prevented and is normal, and it is the one place where the breadth of real text truly
  helps.
- **REDACT** (arXiv 2606.19881) is the nearest public analogue to the *shape* of the hidden set: 51
  entity types, 25 languages with Korean, and an explicit code-switching axis. We never trained on
  it and never downloaded it. It also ships no `LICENSE` file.

### An auditable quarantine

We divide the corpus rows with a seeded shuffle, and we **write the held-out indices to disk**
(`results/pii/data_manifest.json`). So you can check the statement "we did not train on the
evaluation rows". We do not only assert it.

### Leakage, measured by source

The run reports the overlap between each evaluation split and training, and gives the source. The two
sources mean opposite things:

- **An overlap with our generator** breaks the pool partition and makes a `gen` score meaningless.
  It must be zero, and the run **stops** if it is not.
- **An overlap with the corpus rows** is a fact about names. The first full run stopped on three
  names: `이지은`, `조민아` and `한지은`. These are real names in KLUE-NER, and our generator made
  them independently, because Korean given names come from a small inventory. We **report these. We
  do not remove them.** Deletion removes exactly the most frequent names from the held-out set, and
  it biases the set toward the model.

These are the measurements on the reported run:

| split | shares surfaces with our generator | shares surfaces with the corpus rows |
| --- | ---: | ---: |
| `dev` | 180 *(by design. It is the optimistic set)* | 2 |
| `gen` | **0** *(asserted. The run stops if it is not zero)* | 3 |
| `switched` | **0** | 0 |
| `real` | 3 | **315** |

**That last cell limits the score of `real`, and you must not read past it.** We hold out `real` by
row, and not by entity. A news corpus writes about the same people and organisations many times, so
the model also saw 315 of its entity surfaces during training. So its 0.7142 is **not** a clean
measurement of generalisation for names. It measures the performance on new *sentences* about
*entities* that the model saw in part. `gen` is the set with the strong claim behind it. A quarantine
by entity instead of by row corrects this, and it is the correct next step.

---

## 6. Known failure modes and limitations

We state these as limitations. We do not omit them.

1. **There is no documented inventory of Korean given-name syllables.** The research could not find
   one. The 16 syllables that the generator uses are a *plausible construction*. They are not an
   authoritative distribution. Real Korean given names are much more diverse, so the model saw a
   narrower part of the name space than it meets in production. This is the largest known gap in the
   data.

2. **We are both the author and the examiner of the code-switched set.** There is no public EN-KO
   code-switched NER benchmark, so we wrote `switched` here. Its sentence frames come from the
   held-out half, but they are still *our* frames. A good score on it is evidence about our
   generator. It is not evidence about code-switching in the world.

3. **`real` covers only PER and ORG.** The public corpora are general NER, and not PII. So `real`
   tells us nothing about RRN, CARD, PHONE, EMAIL or ADDRESS, and its micro-F1 is **not comparable**
   with the micro-F1 of the synthetic sets. It is a different mixture of types, over different text.

4. **The synthetic scaffolds are narrow.** There are two templates for each generator type: one half
   for training, and one half held out. Real text carries PII in many more contexts. The dev-to-gen
   gap measures how much the model uses the frames. It cannot measure what happens in a frame that
   neither half contains.

5. **The addresses are not fully realistic.** We assemble a Korean address from pools of provinces,
   districts, roads and numbers. The result is structurally correct 도로명주소 and 지번주소, but the
   combinations can be combinations that do not exist. They also do not cover the sub-address forms
   for an apartment or a building.

6. **Inputs are sentences only.** Each example is one sentence. Documents, tables and forms are out
   of the scope of this dataset, and PII usually occurs in them.

7. **There is no adversarial or obfuscated PII.** There are no spaced digits, no `at` for `@`, no
   full-width digits, and no deliberate evasion. A redaction tool that meets hostile input needs
   them.

---

## 7. A research-hygiene incident, recorded

Early in this work, we gave a research agent the task to find Korean PII formats. The agent
**harvested real contact data from about 74 live Korean websites**: the names, the phone numbers and
the addresses of real people and organisations.

We stopped this and purged the harvested data. None of it went into a dataset, a commit or a model in
this repository. We record it here instead of a silent deletion, because a data card that omits it
misrepresents how we made the data.

**This is the rule that we adopted after the incident, and we followed it for everything above.** A
PII format comes from a **specification. It never comes from a harvest of instances.** These actions
are forbidden with no exception: a fetch of any web page to extract PII instances, in any language
and from any site; the writing or execution of a script that crawls and pattern-matches contact data;
and the use of the true details of a real person or a real organisation as an example. We show a
format with synthetic values, constructed from documented rules. This is how we made each value in
this dataset.

---

## 8. Intended use, and use that it is not fit for

**Intended:** to train and evaluate a span tagger for the seven types above, on sentence-length
English, Korean and code-switched text, on premises and with no external API.

**A limit that the optimisation made explicit.** A larger dataset increased the held-out scores on
*our own generator* by a large and real margin (`gen` +0.159 and `switched` +0.196, both many times
the measured run-to-run range). But it moved the real-text performance by +0.021, which is exactly
the noise floor. An improvement to a synthetic generator mostly gives performance on that synthetic
generator. A reader of the headline numbers must give much more weight to `real` than its coverage of
two types suggests, because `real` is the only set here from text that we did not write.

**Not fit for:** production redaction without more evaluation on real data. The balance of precision
and recall here optimises F1. A redaction tool that protects real people must sit nearer to recall,
because an RRN that the tool misses is a disclosure, and a false positive is an inconvenience. The
[design doc](docs/design-track2.md) gives that trade-off in full.

**Also not fit for:** any claim about the seven types over documents, over forms, over adversarial
input, or over name distributions wider than §6.1 describes.

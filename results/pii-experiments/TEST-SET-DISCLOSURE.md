# TEST set: two disclosures

TEST exists so there is one number nothing was tuned against. Two things about it
should be known before its score is read, and both work against taking it at face
value.

## 1. It was observed once, during a smoke test

The `--score-test` code path had never been executed. Rather than discover a bug
in it at the end of a full-scale run, it was smoke-tested on the reduced-scale
`E-plus-corpus-x3` weights.

That run reported **TEST micro-F1 0.9925**, against GEN 0.9606 on the same model.

No configuration was chosen on the basis of that number, and the model it scored
is not the one being shipped. But it *was* seen, and a held-out set that has been
looked at once should say so rather than be presented as pristine.

## 2. It is probably easier than GEN, at exactly the place the model fails

TEST and GEN are not calibrated to equal difficulty — they are simply different
partitions. On overall vocabulary they look comparable: of the tokens in their
sentence frames, GEN has 44 that training never saw and TEST has 49.

But the model's dominant remaining error is a false ORG on an unfamiliar Korean
noun sitting where entities usually sit, and the two sets differ sharply there:

| set | hard-negative frames | carrier noun seen in training? |
| --- | --- | --- |
| GEN | `{X}은 교육에 참석했습니다` | **no** — 교육 is unseen, and it drew 34 false ORG spans |
| GEN | `{X}은 서류를 제출했습니다` | **no** |
| TEST | `{X}은 출장을 다녀왔습니다` | yes — 출장을 appears in a training frame |
| TEST | `{X}은 계약을 검토했습니다` | yes — 계약을 appears in a training frame |

Both of GEN's hard-negative carrier nouns are novel; both of TEST's are familiar.
That is an accident of how the frames were written, not a design choice, and it
means **TEST will tend to read higher than GEN for a reason unrelated to
generalisation**.

## What follows

Report both, and treat GEN as the more demanding of the two rather than treating
TEST as definitive because it is untouched. Being untouched makes TEST honest
about *tuning*; it does not make it hard.

The fix, for anyone continuing this: write the held-out frames so their carrier
vocabulary is unseen by construction, rather than checking afterwards and finding
out one set got lucky.

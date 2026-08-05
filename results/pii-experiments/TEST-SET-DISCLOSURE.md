# TEST set: two disclosures

TEST exists to give one number that we tuned nothing against. You must know two things about
TEST before you read its score. Both of them are reasons not to accept the score as it is.

## 1. We observed it one time, during a smoke test

The `--score-test` code path had never run. We did not want to find a bug in it at the end of
a full-scale run, so we smoke-tested it on the reduced-scale `E-plus-corpus-x3` weights.

That run reported a **TEST micro-F1 of 0.9925**, against a GEN score of 0.9606 on the same
model.

We selected no configuration from that number, and the model that it scored is not the model
that we ship. But we *did* see it. A held-out set that a person looked at one time must say
so. We must not present it as untouched.

## 2. It is probably less difficult than GEN, at the exact place where the model fails

TEST and GEN are not calibrated to the same difficulty. They are only different partitions.
On the full vocabulary they look comparable: of the tokens in their sentence frames, GEN has
44 that training never saw, and TEST has 49.

But the primary remaining error of the model is a false ORG on an unfamiliar Korean noun in
the position where an entity usually sits. And the two sets are very different there:

| set | hard-negative frames | is the carrier noun in training? |
| --- | --- | --- |
| GEN | `{X}은 교육에 참석했습니다` | **no**. 교육 is unseen, and it drew 34 false ORG spans |
| GEN | `{X}은 서류를 제출했습니다` | **no** |
| TEST | `{X}은 출장을 다녀왔습니다` | yes. 출장을 occurs in a training frame |
| TEST | `{X}은 계약을 검토했습니다` | yes. 계약을 occurs in a training frame |

Both hard-negative carrier nouns of GEN are new. Both carrier nouns of TEST are familiar.
This is an accident of how we wrote the frames. It is not a design choice. And it means that
**the TEST score is usually higher than the GEN score, for a reason that has no relation to
generalisation**.

## What follows

Report both scores. Treat GEN as the more difficult of the two. Do not treat TEST as the
final answer because we did not touch it. An untouched set is honest about *tuning*. That
does not make it difficult.

This is the correction, for a person who continues this work: write the held-out frames so
that their carrier vocabulary is unseen by construction. Do not check after the fact and find
that one set was fortunate.

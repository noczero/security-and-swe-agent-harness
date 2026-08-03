"""Entity-level scoring over character spans.

Written before the model, so that when the first number arrives the thing
measuring it is already known-correct.

`seqeval` and friends score **token-index** spans. The graded quantity here is
**character** spans, so using them would report a different number than the one
claimed. Hence a small scorer of our own.

A hit requires the type and *both* offsets to match exactly. That strictness is
the point: an off-by-one is what disqualified an otherwise capable off-the-shelf
model, which returned `김민수는` where the entity was `김민수`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from pii.schema import ENTITY_TYPES, Span

# Below this many gold instances a per-type rate is too noisy to quote without a
# caveat — three lucky hits should not read as 100% precision.
LOW_CONFIDENCE_SUPPORT = 30

BUCKETS = ("en", "ko", "code_switched")


@dataclass
class Score:
    """Precision, recall and F1 for one slice of the data."""

    hits: int = 0
    predicted: int = 0
    gold: int = 0

    @property
    def precision(self) -> float:
        return self.hits / self.predicted if self.predicted else 0.0

    @property
    def recall(self) -> float:
        return self.hits / self.gold if self.gold else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def low_confidence(self) -> bool:
        """True when there is too little gold to quote this rate unqualified."""
        return self.gold < LOW_CONFIDENCE_SUPPORT

    def as_dict(self) -> dict:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "support": self.gold,
            "predicted": self.predicted,
            "hits": self.hits,
            "low_confidence": self.low_confidence,
        }


@dataclass
class Example:
    """One scored text: its gold spans, its predictions, and its language bucket."""

    gold: list[Span]
    predicted: list[Span]
    bucket: str = "en"

    def __post_init__(self):
        if self.bucket not in BUCKETS:
            raise ValueError(f"bucket must be one of {BUCKETS}, got {self.bucket!r}")


@dataclass
class Report:
    overall: Score = field(default_factory=Score)
    by_type: dict[str, Score] = field(default_factory=dict)
    by_bucket: dict[str, Score] = field(default_factory=dict)
    by_bucket_type: dict[tuple[str, str], Score] = field(default_factory=dict)

    @property
    def micro_f1(self) -> float:
        """Pooled over every span — the headline."""
        return self.overall.f1

    @property
    def macro_f1(self) -> float:
        """Unweighted mean over types that actually occur.

        Reported beside micro because micro is dominated by common types and
        will happily hide a type the model never finds.
        """
        present = [s for s in self.by_type.values() if s.gold]
        return sum(s.f1 for s in present) / len(present) if present else 0.0


def _key(span: Span) -> tuple[int, int, str]:
    return (span.start, span.end, span.label)


def _count_hits(gold: list[Span], predicted: list[Span], match: str = "exact") -> Counter:
    """Hits per type, matching repeated entities per occurrence.

    Multiset intersection rather than set intersection: two occurrences of the
    same name are two spans, so finding one of them is 50% recall, not 100%.

    `match="overlap"` relaxes the requirement to *any* character overlap of the
    same type, one prediction to one gold. It exists to score the off-the-shelf
    baseline fairly: that model can only emit word-level spans, so exact-only
    would measure an architectural limit and call it quality. The strict-versus-
    relaxed gap is the evidence, so both are reported and neither alone is.
    """
    if match == "exact":
        matched = Counter(_key(s) for s in gold) & Counter(_key(s) for s in predicted)
        hits = Counter()
        for (_, _, label), count in matched.items():
            hits[label] += count
        return hits

    if match != "overlap":
        raise ValueError(f"match must be 'exact' or 'overlap', got {match!r}")

    hits = Counter()
    taken: set[int] = set()
    for g in gold:
        for index, p in enumerate(predicted):
            if index in taken or p.label != g.label:
                continue
            if p.start < g.end and g.start < p.end:
                taken.add(index)
                hits[g.label] += 1
                break
    return hits


def score(examples: list[Example], match: str = "exact") -> Report:
    """Score predictions against gold, per type and per language bucket."""
    if match not in ("exact", "overlap"):
        raise ValueError(f"match must be 'exact' or 'overlap', got {match!r}")

    report = Report()
    report.by_type = {t: Score() for t in ENTITY_TYPES}
    report.by_bucket = {b: Score() for b in BUCKETS}
    report.by_bucket_type = {(b, t): Score() for b in BUCKETS for t in ENTITY_TYPES}

    for example in examples:
        hits = _count_hits(example.gold, example.predicted, match)
        gold_counts = Counter(s.label for s in example.gold)
        pred_counts = Counter(s.label for s in example.predicted)

        for label in set(gold_counts) | set(pred_counts) | set(hits):
            if label not in report.by_type:
                continue  # a label outside the schema cannot be a hit; ignore it
            for target in (report.by_type[label], report.by_bucket_type[(example.bucket, label)]):
                target.hits += hits[label]
                target.gold += gold_counts[label]
                target.predicted += pred_counts[label]

        for target in (report.overall, report.by_bucket[example.bucket]):
            target.hits += sum(hits.values())
            target.gold += len(example.gold)
            target.predicted += len(example.predicted)

    return report


def as_dict(report: Report) -> dict:
    """The whole report as JSON-serialisable primitives."""
    return {
        "micro_f1": round(report.micro_f1, 4),
        "macro_f1": round(report.macro_f1, 4),
        "overall": report.overall.as_dict(),
        "by_type": {t: s.as_dict() for t, s in report.by_type.items() if s.gold or s.predicted},
        "by_bucket": {b: s.as_dict() for b, s in report.by_bucket.items() if s.gold or s.predicted},
        "by_bucket_type": {
            f"{b}/{t}": s.as_dict()
            for (b, t), s in report.by_bucket_type.items()
            if s.gold or s.predicted
        },
    }


def render(report: Report, title: str = "results") -> str:
    """A markdown table. Support is always shown; thin rows are marked."""
    lines = [
        f"### {title}",
        "",
        f"**micro-F1 {report.micro_f1:.4f}** · macro-F1 {report.macro_f1:.4f} · "
        f"{report.overall.gold} gold spans",
        "",
        "| bucket | entity | P | R | F1 | support |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for bucket in BUCKETS:
        overall = report.by_bucket[bucket]
        if not overall.gold and not overall.predicted:
            continue
        lines.append(
            f"| **{bucket}** | *all* | {overall.precision:.3f} | {overall.recall:.3f} | "
            f"**{overall.f1:.3f}** | {overall.gold} |"
        )
        for entity in ENTITY_TYPES:
            s = report.by_bucket_type[(bucket, entity)]
            if not s.gold and not s.predicted:
                continue
            flag = " ⚠︎" if s.low_confidence else ""
            lines.append(
                f"| {bucket} | {entity} | {s.precision:.3f} | {s.recall:.3f} | "
                f"{s.f1:.3f} | {s.gold}{flag} |"
            )
    lines += ["", f"⚠︎ fewer than {LOW_CONFIDENCE_SUPPORT} gold instances — rate is not reliable."]
    return "\n".join(lines)


def render_comparison(reports: dict[str, Report], title: str = "side by side") -> str:
    """Every evaluation set in one table, so a gap between them cannot be buried.

    This exists for the DEV-to-GEN difference specifically. DEV shares entity
    pools and sentence scaffolds with training; GEN shares neither. Printing
    them apart would let a memorisation score read as a skill score.
    """
    names = list(reports)
    lines = [
        f"### {title}",
        "",
        "| set | micro-F1 | macro-F1 | P | R | gold spans |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in names:
        report = reports[name]
        lines.append(
            f"| **{name}** | **{report.micro_f1:.4f}** | {report.macro_f1:.4f} | "
            f"{report.overall.precision:.3f} | {report.overall.recall:.3f} | {report.overall.gold} |"
        )

    lines += ["", "F1 per entity type, per set (support in brackets):", ""]
    lines.append("| entity | " + " | ".join(names) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in names) + " |")
    for entity in ENTITY_TYPES:
        cells = []
        seen = False
        for name in names:
            s = reports[name].by_type[entity]
            if not s.gold and not s.predicted:
                cells.append("—")
                continue
            seen = True
            flag = "⚠︎" if s.low_confidence else ""
            cells.append(f"{s.f1:.3f} ({s.gold}){flag}")
        if seen:
            lines.append(f"| {entity} | " + " | ".join(cells) + " |")

    lines += ["", "F1 per language bucket, per set:", ""]
    lines.append("| bucket | " + " | ".join(names) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in names) + " |")
    for bucket in BUCKETS:
        cells = []
        seen = False
        for name in names:
            s = reports[name].by_bucket[bucket]
            if not s.gold and not s.predicted:
                cells.append("—")
                continue
            seen = True
            cells.append(f"{s.f1:.3f} ({s.gold})")
        if seen:
            lines.append(f"| {bucket} | " + " | ".join(cells) + " |")

    lines += ["", f"⚠︎ fewer than {LOW_CONFIDENCE_SUPPORT} gold instances — rate is not reliable."]
    return "\n".join(lines)

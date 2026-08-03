"""Train the PII tagger and report honest numbers, in one command.

    uv run --frozen python scripts/train_pii.py

Everything the report quotes is produced here: the four evaluation sets scored
side by side, per language bucket and per entity type with support counts, the
seeds that produced them, and a measured — not assumed — statement about whether
this backend reproduces.

The side-by-side table is the point of the script. DEV shares entity pools and
sentence scaffolds with training; GEN shares neither. Reported apart, a
memorisation score reads as a skill score, which is exactly what the pipeline
proof's perfect F1 was.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pii import model as pii_model
from pii.corpora import CORPORA, DROPPED, REJECTED, write_manifest
from pii.datasets import build, leakage_report, support, training_examples
from pii.synth import TRAIN_SCAFFOLDS
from pii.scoring import Example, Report, as_dict, render, render_comparison, score

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "results" / "pii"
DEFAULT_WEIGHTS = ROOT / "models" / "pii-xlmr"

# Reported in the order that makes the gap unmissable: the optimistic set first,
# then the ones that were actually held out. TEST is appended only when it is
# explicitly asked for.
EVAL_ORDER = ("dev", "gen", "switched", "real")


def rel(path: Path) -> str:
    """Repo-relative when it can be, absolute otherwise."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_corpus_rows(limit: int, log) -> list:
    """Public corpus rows, or nothing if the download is switched off."""
    if limit <= 0:
        log("corpora: skipped (--corpus-limit 0)")
        return []
    from pii.corpora import load_few_nerd, load_klue_ner

    rows = []
    for name, loader in (("KLUE-NER", load_klue_ner), ("Few-NERD", load_few_nerd)):
        loaded = loader(limit=limit)
        log(f"corpora: {name} -> {len(loaded)} usable rows")
        rows.extend(loaded)
    return rows


def evaluate(split, model, tokenizer, *, device: str, batch_size: int) -> tuple[Report, float]:
    """Score one split, and time it, on the device we claim to serve from."""
    texts = [e.text for e in split.examples]
    start = time.perf_counter()
    predicted = pii_model.predict(texts, model, tokenizer, device=device, batch_size=batch_size)
    elapsed = time.perf_counter() - start
    scored = [
        Example(gold=example.spans, predicted=spans, bucket=example.bucket)
        for example, spans in zip(split.examples, predicted)
    ]
    return score(scored), elapsed / max(len(texts), 1) * 1000


def eval_fingerprints(splits: dict, eval_order) -> dict:
    """A hash of each evaluation set's contents.

    Two runs are only comparable if these match. Editing the generator between
    two queued experiments silently gave one of them a harder evaluation set than
    the other, and nothing in the output said so — this is that guard.
    """
    out = {}
    for name in eval_order:
        split = splits.get(name)
        if split is None:
            continue
        blob = "\u0000".join(e.text for e in split.examples).encode()
        out[name] = {"n": len(split.examples), "sha256": hashlib.sha256(blob).hexdigest()[:16]}
    return out


def environment() -> dict:
    import torch
    import transformers

    lock = ROOT / "uv.lock"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest()[:16] if lock.exists() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=20000, help="synthetic training examples")
    parser.add_argument("--dev-size", type=int, default=600)
    parser.add_argument("--gen-size", type=int, default=800)
    parser.add_argument("--switched-size", type=int, default=600)
    parser.add_argument("--corpus-limit", type=int, default=4000, help="rows per public corpus; 0 skips them")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=0, help="generator, partition and training seed")
    parser.add_argument("--device", default="auto", help="auto | mps | cpu")
    parser.add_argument("--eval-device", default="cpu", help="inference target; cpu is what we ship")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--skip-determinism", action="store_true")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="load --weights and score them without training. Lets several configurations be\n             compared on identical evaluation sets without paying for a retrain each time.",
    )
    parser.add_argument(
        "--train-scaffolds",
        default=",".join(str(i) for i in TRAIN_SCAFFOLDS),
        help="comma-separated scaffold indices training may use; '0,1' reproduces the shipped model",
    )
    parser.add_argument(
        "--score-test",
        action="store_true",
        help="also score the untouched TEST set. Nothing should be tuned against it, so this is "
             "opt-in: it is meant to be run once, on the configuration already chosen.",
    )
    parser.add_argument("--train-distractors", type=int, default=0,
                        help="sentences with numbers but no PII, appended to training")
    parser.add_argument("--widen-train-names", action="store_true",
                        help="add extra Korean surnames/given syllables to the TRAINING pool only")
    parser.add_argument("--corpus-repeat", type=int, default=1,
                        help="oversample the corpus training rows; leaves REAL untouched")
    parser.add_argument("--train-text-distractors", type=int, default=0,
                        help="prose sentences with no PII and no numbers, training only")
    parser.add_argument("--label", default="", help="name for this run, recorded in metrics.json")
    args = parser.parse_args()

    train_scaffolds = tuple(int(i) for i in args.train_scaffolds.split(",") if i.strip() != "")
    eval_order = EVAL_ORDER + (("test",) if args.score_test else ())

    def log(message: str = "") -> None:
        print(message, flush=True)

    started = time.time()
    device = pii_model.pick_device(args.device)
    log(f"device: train={device} eval={args.eval_device}  seed={args.seed}")
    log(f"training scaffolds: {train_scaffolds}"
        + ("  (TEST will be scored)" if args.score_test else ""))

    corpus_rows = load_corpus_rows(args.corpus_limit, log)
    splits = build(
        n_train=args.train_size,
        n_dev=args.dev_size,
        n_gen=args.gen_size,
        n_switched=args.switched_size,
        seed=args.seed,
        corpus_rows=corpus_rows or None,
        train_scaffolds=train_scaffolds,
        train_distractors=args.train_distractors,
        widen_train_names=args.widen_train_names,
        corpus_repeat=args.corpus_repeat,
        train_text_distractors=args.train_text_distractors,
    )
    for name, split in splits.items():
        log(f"split {name}: {len(split)} examples")

    leakage = leakage_report(splits)
    for held_out in ("gen", "test"):
        if leakage.get(held_out):
            raise SystemExit(
                f"{held_out.upper()} leaks {len(leakage[held_out])} entity surfaces from our own "
                f"generator — refusing to report a number that cannot be trusted: "
                f"{leakage[held_out][:5]}"
            )
    log(f"leakage check: GEN shares 0 entity surfaces with the synthetic training data "
        f"(DEV shares {len(leakage.get('dev', []))}, by design)")
    coincidences = leakage.get("gen_vs_corpus", [])
    if coincidences:
        log(f"  GEN coincides with {len(coincidences)} name(s) occurring in the public corpus "
            f"rows: {coincidences} — reported, not removed (see leakage_report)")

    train_set = training_examples(splits)

    if args.eval_only:
        if not args.weights.exists():
            raise SystemExit(f"--eval-only needs trained weights; nothing at {args.weights}")
        log(f"\nevaluation only — loading {rel(args.weights)}, not training")
        # REAL is a quarantined slice of whatever corpus list was handed to
        # quarantine(), and the slices at different --corpus-limit values are NOT
        # nested. Scoring a model against a REAL built at a different limit put
        # 83% of that set inside the model's own training data and inflated its
        # score by 0.13. Refuse rather than repeat it.
        recorded = args.weights / "training_config.json"
        if not recorded.exists() and args.corpus_limit > 0:
            log("  WARNING: these weights carry no training_config.json, so the corpus-limit they "
                "were trained with is unknown. If it differs from this run's, REAL contains rows "
                "the model trained on and its score is meaningless. Pass --corpus-limit 0 to skip "
                "REAL unless you know the limits match.")
        if recorded.exists() and args.corpus_limit > 0:
            trained_with = json.loads(recorded.read_text()).get("corpus_limit")
            if trained_with is not None and trained_with != args.corpus_limit:
                raise SystemExit(
                    f"these weights were trained with --corpus-limit {trained_with}, but this "
                    f"evaluation builds REAL with --corpus-limit {args.corpus_limit}. The two "
                    "quarantines are not nested, so REAL would contain rows the model trained "
                    f"on. Re-run with --corpus-limit {trained_with}, or --corpus-limit 0 to skip "
                    "REAL entirely."
                )
        model, tokenizer = pii_model.load_trained(args.weights, device=args.eval_device)
        stats = None
    else:
        tokenizer = pii_model.load_tokenizer()
        # Seeded here, not only inside train(): the classification head is randomly
        # initialised at construction, so a seed applied afterwards leaves the single
        # most consequential random draw of the run unpinned.
        pii_model.pin_seeds(args.seed)
        model = pii_model.build_model(device=device)
        log(f"\ntraining on {len(train_set)} examples ...")
        stats = pii_model.train(
            model,
            tokenizer,
            train_set,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            log=log,
        )
        log(f"trained {stats.steps} steps in {stats.seconds / 60:.1f} min "
            f"({stats.seconds / stats.steps * 1000:.0f} ms/step, final loss {stats.final_loss:.4f})")
        if stats.peak_mps_gb:
            log(f"peak MPS driver allocation: {stats.peak_mps_gb:.2f} GB")

        args.weights.mkdir(parents=True, exist_ok=True)
        pii_model.save(model, tokenizer, args.weights)
        # Recorded beside the weights so a later --eval-only run can tell whether
        # its REAL split is one this model was trained on. See the guard below.
        (args.weights / "training_config.json").write_text(json.dumps({
            "corpus_limit": args.corpus_limit,
            "seed": args.seed,
            "train_scaffolds": list(train_scaffolds),
            "train_distractors": args.train_distractors,
            "train_text_distractors": args.train_text_distractors,
            "widen_train_names": args.widen_train_names,
            "corpus_repeat": args.corpus_repeat,
            "label": args.label,
        }, indent=2))
        log(f"weights saved to {rel(args.weights)}")

    model = model.to(args.eval_device)
    reports: dict[str, Report] = {}
    latencies: dict[str, float] = {}
    log("")
    for name in eval_order:
        if name not in splits:
            continue
        report, per_sentence = evaluate(
            splits[name], model, tokenizer, device=args.eval_device, batch_size=32
        )
        reports[name] = report
        latencies[name] = round(per_sentence, 2)
        log(f"{name:9s} micro-F1 {report.micro_f1:.4f}  macro-F1 {report.macro_f1:.4f}  "
            f"({report.overall.gold} gold spans, {per_sentence:.1f} ms/sentence)")

    determinism: dict = {}
    if not args.skip_determinism and stats is not None:
        log("\nmeasuring determinism ...")
        probe_texts = [e.text for e in splits["gen"].examples[:16]]
        determinism["forward_eval_device"] = pii_model.forward_determinism(
            model, tokenizer, probe_texts, device=args.eval_device
        )
        if device != args.eval_device:
            determinism["forward_train_device"] = pii_model.forward_determinism(
                model.to(device), tokenizer, probe_texts, device=device
            )
            model = model.to(args.eval_device)
        probe_examples = train_set[:96]
        determinism["training"] = pii_model.training_determinism(
            probe_examples, tokenizer, device=device, seed=args.seed
        )
        if device != "cpu":
            # The control. Without it, "MPS did not reproduce" could equally be a
            # bug in our seeding, and there would be no way to tell from the report.
            determinism["training_cpu_control"] = pii_model.training_determinism(
                probe_examples, tokenizer, device="cpu", seed=args.seed
            )
        for key, value in determinism.items():
            log(f"  {key}: {json.dumps(value)}")

    wall_clock = time.time() - started
    peak_rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # macOS reports bytes

    metrics = {
        "config": {
            "base_model": pii_model.BASE_MODEL,
            "max_length": pii_model.MAX_LENGTH,
            "seed": args.seed,
            "train_device": device,
            "eval_device": args.eval_device,
            "sizes": {name: len(split) for name, split in splits.items()},
            "corpus_limit": args.corpus_limit,
            "train_scaffolds": list(train_scaffolds),
            "train_distractors": args.train_distractors,
            "widen_train_names": args.widen_train_names,
            "corpus_repeat": args.corpus_repeat,
            "train_text_distractors": args.train_text_distractors,
            "label": args.label,
            "scored_test": args.score_test,
        },
        "environment": environment(),
        "eval_fingerprints": eval_fingerprints(splits, eval_order),
        "training": stats.as_dict() if stats else None,
        "determinism": determinism,
        "evaluation": {name: as_dict(report) for name, report in reports.items()},
        "eval_ms_per_sentence": latencies,
        "support": support(splits),
        "leakage": {
            "counts": {name: len(shared) for name, shared in leakage.items()},
            "gen_vs_synthetic_train": leakage.get("gen", []),
            "gen_vs_corpus_train": leakage.get("gen_vs_corpus", []),
        },
        "corpora": {
            "used": {k: v.name for k, v in CORPORA.items()},
            "rejected": REJECTED,
            "dropped_labels": DROPPED,
        },
        "wall_clock_seconds": round(wall_clock, 1),
        "peak_process_rss_gb": round(peak_rss_gb, 2),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    if splits.get("real") is not None and splits["real"].manifest:
        write_manifest(args.out / "data_manifest.json", {"corpus_holdout": splits["real"].manifest})

    (args.out / "REPORT.md").write_text(build_report(metrics, reports, splits, eval_order))
    log(f"\nwrote {rel(args.out / 'metrics.json')} and {rel(args.out / 'REPORT.md')}")
    log(f"total wall clock {wall_clock / 60:.1f} min, peak process RSS {peak_rss_gb:.2f} GB")


def build_report(metrics: dict, reports: dict[str, Report], splits: dict, eval_order=EVAL_ORDER) -> str:
    gap = None
    if "dev" in reports and "gen" in reports:
        gap = reports["dev"].micro_f1 - reports["gen"].micro_f1

    training = metrics["training"]
    headline = (
        f"`{pii_model.BASE_MODEL}`, seed {metrics['config']['seed']}, "
        f"trained on {training['n_examples']} examples "
        f"({training['epochs']} epochs, {training['steps']} steps) "
        f"in {training['seconds'] / 60:.1f} min on {training['device']}."
        if training
        else f"`{pii_model.BASE_MODEL}`, seed {metrics['config']['seed']} — **evaluation only**, "
             "scoring previously trained weights."
    )
    lines = [
        "# PII tagger — training run",
        "",
        headline,
        "",
        "## Sets, and what each one is worth",
        "",
        "| set | what it measures |",
        "| --- | --- |",
    ]
    for name in eval_order:
        if name in splits:
            flag = " **(optimistic)**" if splits[name].optimistic else ""
            lines.append(f"| `{name}`{flag} | {splits[name].note} |")

    lines += ["", render_comparison(reports, title="All sets, side by side"), ""]

    if gap is not None:
        lines += [
            "### The DEV-to-GEN gap",
            "",
            f"DEV micro-F1 {reports['dev'].micro_f1:.4f} · GEN micro-F1 {reports['gen'].micro_f1:.4f} "
            f"· **gap {gap:+.4f}**.",
            "",
            "DEV reuses the training entity pools and the training sentence scaffolds; GEN reuses "
            "neither. The gap is therefore a property of the *data*, not of the model: it is how "
            "much of the DEV score comes from having seen these exact entities in these exact "
            "frames. A small gap means the entities were learned. A large one means the frames "
            "were memorised — which is what the pipeline proof's F1 = 1.000 actually measured.",
            "",
        ]

    coincidences = metrics["leakage"]["gen_vs_corpus_train"]
    lines += [
        "### Leakage, checked rather than promised",
        "",
        f"GEN shares **{len(metrics['leakage']['gen_vs_synthetic_train'])}** entity surfaces with "
        "our generator's training half. That is asserted in code and the run aborts if it is ever "
        "non-zero — it has already caught one real leak, where English organisation names were a "
        "module constant rather than a partitioned pool.",
        "",
    ]
    if coincidences:
        lines += [
            f"GEN does share **{len(coincidences)}** name(s) with the public corpus rows: "
            + ", ".join(f"`{c}`" for c in coincidences)
            + ". These are not a partition failure — they are real Korean names our generator "
            "independently produced, because given names come from a small inventory. They are "
            "reported rather than removed: deleting them would strip exactly the most common "
            "names from the held-out set and bias it in the model's favour.",
            "",
        ]

    if "real" in reports:
        lines += [
            "### A caveat on REAL",
            "",
            "The public corpora are general NER, not PII, so only `PER` and `ORG` transfer. REAL "
            "therefore says nothing about `RRN`, `CARD`, `PHONE`, `EMAIL` or `ADDRESS`, and its "
            "micro-F1 is not comparable with the synthetic sets' — it is a different mix of types "
            "over naturally-occurring text.",
            "",
        ]

    lines += ["## Determinism, measured", ""]
    determinism = metrics["determinism"]
    if determinism:
        training = determinism.get("training", {})
        control = determinism.get("training_cpu_control")
        if training and not training.get("weights_identical") and control and control.get("weights_identical"):
            lines += [
                f"**Training on `{training['device']}` is not reproducible; on CPU it is.** Two runs "
                f"from seed {training['seed']}, identical data in identical order, diverge by up to "
                f"`{training['max_parameter_delta']:.2e}` per parameter after {training['steps']} steps "
                f"on `{training['device']}`, and by exactly 0 on CPU. The seeding is therefore correct "
                "and the nondeterminism is the backend's.",
                "",
                "The consequence is concrete: a number in this report cannot be reproduced to the last "
                "decimal by re-running the command, only to within run-to-run variation. Anyone quoting "
                "it should treat the trailing digits as noise. Forward passes *are* bitwise identical, "
                "so inference — the thing that ships — is reproducible.",
                "",
            ]
        for key, value in determinism.items():
            lines.append(f"- **{key}** — `{json.dumps(value)}`")
        lines += [
            "",
            "Pinned seeds are a claim about our code. These numbers are a claim about the "
            "backend underneath it, which is why they are measured rather than asserted.",
            "",
        ]
    else:
        lines += ["Not measured this run (`--skip-determinism`).", ""]

    lines += [
        "## Cost",
        "",
        f"- Wall clock: **{metrics['wall_clock_seconds'] / 60:.1f} min** end to end",
        f"- Peak MPS driver allocation: **{training.get('peak_mps_gb') if training else 'n/a'} GB**",
        f"- Peak process RSS: **{metrics['peak_process_rss_gb']} GB**",
        f"- CPU inference: " + ", ".join(f"{v} ms/sentence on `{k}`" for k, v in metrics["eval_ms_per_sentence"].items()),
        "",
        "## Reproducing this",
        "",
        "```bash",
        "uv sync --frozen",
        "uv run --frozen python scripts/train_pii.py",
        "```",
        "",
        f"Environment recorded in `metrics.json`: torch {metrics['environment']['torch']}, "
        f"transformers {metrics['environment']['transformers']}, "
        f"`uv.lock` sha256 `{metrics['environment']['uv_lock_sha256']}`.",
        "",
        "## Per-set detail",
        "",
    ]
    for name, report in reports.items():
        lines += [render(report, title=f"`{name}`"), ""]

    return "\n".join(lines)


if __name__ == "__main__":
    main()

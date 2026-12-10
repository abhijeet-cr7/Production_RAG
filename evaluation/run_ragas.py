"""RAGAS evaluation of the online RAG pipeline.

Each question in a JSONL dataset is run through the real pipeline in-process
(the same rewrite, hybrid retrieval, reranking, grading, verification and tenant
policies as ``POST /query``). The answer and the chunks it was generated from are
then scored with RAGAS, using a Groq model as the judge.

    python -m evaluation.run_ragas --dataset evaluation/datasets/sample.jsonl \\
        --min faithfulness=0.8 --min context_recall=0.7

Dataset lines: ``{"id": "...", "question": "...", "reference": "...", "source_in": [...]}``;
only ``question`` is required. ``reference`` (the ground-truth answer) is needed
by context_precision, context_recall and factual_correctness.

Outputs, under ``--out`` (default ``evaluation/results/<timestamp>/``):
``responses.jsonl`` (pipeline output, re-scorable with ``--responses``),
``scores.jsonl`` (per-question metrics) and ``summary.json`` (means + pipeline signals).
Exit code 1 when a ``--min`` threshold is not met, 2 on bad input.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.settings import settings

logger = logging.getLogger("evaluation.ragas")

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "datasets" / "sample.jsonl"

NO_REFERENCE_METRICS = ("faithfulness", "answer_relevancy")
REFERENCE_METRICS = ("context_precision", "context_recall", "factual_correctness")
ALL_METRICS = NO_REFERENCE_METRICS + REFERENCE_METRICS
DEFAULT_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


class DatasetError(ValueError):
    """The dataset or responses file cannot be used."""


# ── Dataset ──────────────────────────────────────────────────────────────────


def load_jsonl(path: Path, required: tuple[str, ...]) -> list[dict]:
    if not path.is_file():
        raise DatasetError(f"{path}: file not found")
    rows: list[dict] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path}:{n}: invalid JSON ({exc.msg})") from exc
        if not isinstance(row, dict):
            raise DatasetError(f"{path}:{n}: expected a JSON object")
        for key in required:
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise DatasetError(f"{path}:{n}: '{key}' must be a non-empty string")
        row.setdefault("id", str(n))
        rows.append(row)
    if not rows:
        raise DatasetError(f"{path}: no samples")
    return rows


def select_metrics(requested: list[str], records: list[dict]) -> list[str]:
    """The requested metrics that can be computed for these records.

    Reference-based metrics are dropped (with a warning) unless every record has
    a reference: a partial reference column would silently average over fewer rows.
    """
    unknown = sorted(set(requested) - set(ALL_METRICS))
    if unknown:
        raise DatasetError(f"unknown metric(s) {unknown}; choose from {list(ALL_METRICS)}")
    if all(str(r.get("reference") or "").strip() for r in records):
        return list(requested)
    dropped = [m for m in requested if m in REFERENCE_METRICS]
    if dropped:
        logger.warning("Skipping %s: not every sample has a 'reference'.", ", ".join(dropped))
    return [m for m in requested if m not in REFERENCE_METRICS]


# ── Collection: run the pipeline ─────────────────────────────────────────────


def _eval_principal(tenant: str, groups: list[str], clearance: int):
    from online_pipeline.auth.principal import SCOPE_QUERY, SCOPE_WEB, Principal

    return Principal(
        user_id="ragas-eval",
        tenant_id=tenant,
        groups=frozenset(groups),
        clearance=clearance,
        scopes=frozenset({SCOPE_QUERY, SCOPE_WEB}),
    )


async def _collect(samples: list[dict], principal: Any, top_k: int, web_search: bool | None) -> list[dict]:
    from online_pipeline.api import gateway

    records: list[dict] = []
    async with gateway.lifespan(gateway.app):
        for i, sample in enumerate(samples, start=1):
            logger.info("[%d/%d] %s", i, len(samples), sample["question"][:80])
            request = gateway.QueryRequest(
                query=sample["question"],
                source_in=sample.get("source_in"),
                top_k=top_k,
                web_search=web_search,
            )
            contexts: list[str] = []
            record: dict[str, Any] = {
                "id": sample["id"],
                "user_input": sample["question"],
                "reference": sample.get("reference"),
            }
            try:
                response, _ = gateway._answer_query(request, principal, contexts_out=contexts)
            except Exception as exc:  # noqa: BLE001 - one failing question must not end the run
                logger.error("Pipeline failed for sample %s: %s", sample["id"], exc)
                record["error"] = f"{type(exc).__name__}: {exc}"
                records.append(record)
                continue
            record.update(
                response=response.answer,
                retrieved_contexts=contexts,
                pipeline={
                    "grounded": response.grounded,
                    "answer_useful": response.answer_useful,
                    "generation_attempts": response.generation_attempts,
                    "web_search_used": response.web_search_used,
                    "verification_ok": None if response.verification is None else response.verification.get("ok"),
                    "needs_review": response.needs_review,
                    "warnings": response.warnings,
                    "n_sources": len(response.sources),
                },
            )
            records.append(record)
    return records


def collect_responses(
    samples: list[dict], *, tenant: str, groups: list[str], clearance: int, top_k: int, web_search: bool | None
) -> list[dict]:
    principal = _eval_principal(tenant, groups, clearance)
    return asyncio.run(_collect(samples, principal, top_k, web_search))


# ── Scoring ──────────────────────────────────────────────────────────────────


def _build_metrics(names: list[str]) -> dict[str, Any]:
    from ragas.metrics import (
        FactualCorrectness,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    factories = {
        "faithfulness": Faithfulness,
        "answer_relevancy": ResponseRelevancy,
        "context_precision": LLMContextPrecisionWithReference,
        "context_recall": LLMContextRecall,
        "factual_correctness": FactualCorrectness,
    }
    return {name: factories[name]() for name in names}


def _score_value(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def score_records(
    records: list[dict], metric_names: list[str], *, judge_model: str, embedding_model: str, max_workers: int
) -> list[dict]:
    """Score answered records with RAGAS; returns one ``{id, <metric>: float|None}`` per record."""
    scorable = [r for r in records if "error" not in r]
    if not scorable or not metric_names:
        return []
    if not settings.groq_api_key:
        raise DatasetError("GROQ_API_KEY is not set; it is needed for the RAGAS judge model.")

    from langchain_groq import ChatGroq
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    dataset = EvaluationDataset.from_list([
        {
            "user_input": r["user_input"],
            "response": r["response"],
            "retrieved_contexts": r["retrieved_contexts"],
            **({"reference": r["reference"]} if r.get("reference") else {}),
        }
        for r in scorable
    ])
    metrics = _build_metrics(metric_names)
    result = evaluate(
        dataset=dataset,
        metrics=list(metrics.values()),
        llm=LangchainLLMWrapper(ChatGroq(model=judge_model, api_key=settings.groq_api_key, temperature=0)),
        embeddings=LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=embedding_model)),
        # Free-tier judges rate-limit hard; few workers and retries beat a wall of 429s.
        run_config=RunConfig(max_workers=max_workers, timeout=180, max_retries=6),
        raise_exceptions=False,
    )
    frame = result.to_pandas()
    columns = {name: _metric_column(metric.name, list(frame.columns)) for name, metric in metrics.items()}
    return [
        {"id": r["id"], **{name: _score_value(row.get(column)) for name, column in columns.items()}}
        for r, row in zip(scorable, frame.to_dict(orient="records"))
    ]


def _metric_column(metric_name: str, columns: list[str]) -> str | None:
    """RAGAS suffixes some columns with their mode, e.g. ``factual_correctness(mode=f1)``."""
    if metric_name in columns:
        return metric_name
    return next((c for c in columns if c.startswith(f"{metric_name}(")), None)


# ── Reporting ────────────────────────────────────────────────────────────────


def _rate(values: list[Any]) -> float | None:
    known = [bool(v) for v in values if v is not None]
    return round(sum(known) / len(known), 4) if known else None


def summarize(records: list[dict], scores: list[dict], metric_names: list[str]) -> dict:
    metrics: dict[str, dict] = {}
    for name in metric_names:
        values = [s[name] for s in scores if s.get(name) is not None]
        metrics[name] = {
            "mean": round(sum(values) / len(values), 4) if values else None,
            "scored": len(values),
            "failed": len(scores) - len(values),
        }
    answered = [r for r in records if "error" not in r and "pipeline" in r]
    pipeline = [r["pipeline"] for r in answered]
    return {
        "samples": len(records),
        "pipeline_errors": sum("error" in r for r in records),
        "metrics": metrics,
        "pipeline": {
            "grounded_rate": _rate([p.get("grounded") for p in pipeline]),
            "answer_useful_rate": _rate([p.get("answer_useful") for p in pipeline]),
            "verification_ok_rate": _rate([p.get("verification_ok") for p in pipeline]),
            "web_search_rate": _rate([p.get("web_search_used") for p in pipeline]),
            "needs_review_rate": _rate([p.get("needs_review") for p in pipeline]),
            "mean_generation_attempts": (
                round(sum(p.get("generation_attempts", 1) for p in pipeline) / len(pipeline), 4)
                if pipeline else None
            ),
        },
    }


def parse_threshold(text: str) -> tuple[str, float]:
    name, sep, value = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected metric=value, got {text!r}")
    if name not in ALL_METRICS:
        raise argparse.ArgumentTypeError(f"unknown metric {name!r}; choose from {list(ALL_METRICS)}")
    try:
        return name, float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"threshold for {name!r} is not a number: {value!r}") from exc


def check_thresholds(summary: dict, minimums: dict[str, float]) -> list[str]:
    """Human-readable failures; a metric that was not scored at all fails its threshold."""
    failures = []
    for name, bound in minimums.items():
        mean = summary["metrics"].get(name, {}).get("mean")
        if mean is None:
            failures.append(f"{name}: no score (minimum {bound})")
        elif mean < bound:
            failures.append(f"{name}: {mean:.3f} < {bound}")
    return failures


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _print_summary(summary: dict) -> None:
    print(f"\nRAGAS evaluation — {summary['samples']} samples, {summary['pipeline_errors']} pipeline errors")
    for name, m in summary["metrics"].items():
        mean = "n/a" if m["mean"] is None else f"{m['mean']:.3f}"
        print(f"  {name:<22} {mean:>6}   ({m['scored']} scored, {m['failed']} failed)")
    print("Pipeline signals:")
    for name, value in summary["pipeline"].items():
        print(f"  {name:<26} {'n/a' if value is None else value}")


# ── CLI ──────────────────────────────────────────────────────────────────────


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate the RAG pipeline with RAGAS.")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="JSONL of questions (default: sample)")
    src.add_argument("--responses", type=Path, help="Re-score a responses.jsonl from an earlier run")
    p.add_argument("--out", type=Path, help="Output directory (default: evaluation/results/<UTC timestamp>)")
    p.add_argument("--metrics", default=",".join(DEFAULT_METRICS), help=f"Comma separated, from {list(ALL_METRICS)}")
    p.add_argument("--min", dest="minimums", type=parse_threshold, action="append", default=[],
                   metavar="METRIC=VALUE", help="Fail (exit 1) when the mean is below VALUE; repeatable")
    p.add_argument("--collect-only", action="store_true", help="Run the pipeline and save responses; skip scoring")
    p.add_argument("--tenant", default="dev", help="Tenant to query as (AUTH_MODE=disabled uses 'dev')")
    p.add_argument("--groups", default="dev", help="Comma separated groups of the evaluation principal")
    p.add_argument("--clearance", type=int, default=3, help="Clearance of the evaluation principal")
    p.add_argument("--top-k", type=int, default=settings.top_k_rerank)
    p.add_argument("--no-web", action="store_true", help="Evaluate the local corpus only (no Tavily top-up)")
    p.add_argument("--judge-model", default="openai/gpt-oss-120b", help="Groq model used as the RAGAS judge")
    p.add_argument("--embedding-model", default=settings.embedding_model,
                   help="sentence-transformers model for answer_relevancy")
    p.add_argument("--max-workers", type=int, default=2, help="Concurrent judge calls")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parser().parse_args(argv)
    out = args.out or ROOT / "results" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        if args.responses:
            records = load_jsonl(args.responses, required=("user_input",))
        else:
            samples = load_jsonl(args.dataset, required=("question",))
            records = collect_responses(
                samples,
                tenant=args.tenant,
                groups=[g for g in args.groups.split(",") if g],
                clearance=args.clearance,
                top_k=args.top_k,
                web_search=False if args.no_web else None,
            )
        out.mkdir(parents=True, exist_ok=True)
        if not args.responses:
            _write_jsonl(out / "responses.jsonl", records)
        if args.collect_only:
            print(f"Responses written to {out / 'responses.jsonl'}")
            return 0

        metric_names = select_metrics([m.strip() for m in args.metrics.split(",") if m.strip()], records)
        scores = score_records(
            records, metric_names,
            judge_model=args.judge_model, embedding_model=args.embedding_model, max_workers=args.max_workers,
        )
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    summary = summarize(records, scores, metric_names)
    _write_jsonl(out / "scores.jsonl", scores)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _print_summary(summary)
    print(f"\nResults in {out}")

    failures = check_thresholds(summary, dict(args.minimums))
    for failure in failures:
        print(f"THRESHOLD FAILED  {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""RAGAS evaluation harness: what reaches the judge and how results gate a run."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from evaluation import run_ragas as rr
from online_pipeline.auth.policy import TenantPolicy, TenantPolicyStore
from online_pipeline.auth.principal import Principal
from online_pipeline.context_builder.builder import ContextBuilder


def chunk(text: str, doc_id: str) -> dict:
    return {"text": text, "metadata": {
        "doc_id": doc_id, "tenant_id": "eq", "owner_id": "alice", "acl_groups": [], "acl_public": True,
        "classification": 0, "trust_tier": "internal", "source": f"{doc_id}.txt"}}


class TestContextCapture:
    def test_contexts_out_receives_the_chunks_the_answer_was_generated_from(self, monkeypatch):
        from online_pipeline.api import gateway as g

        monkeypatch.setattr(g.settings, "answer_grading_enabled", False)
        store = TenantPolicyStore(tenants={"eq": TenantPolicy(require_verified_sources=False)})
        # A small budget: only the first chunk fits the prompt, so only it is a context.
        builder = ContextBuilder(max_tokens=30)
        stubs = [
            patch.object(g, "_stage_rewrite", side_effect=lambda q: q),
            patch.object(g, "_stage_embed", return_value=[0.0]),
            patch.object(g, "_stage_retrieve", return_value=[chunk("Revenue was EUR 412.5 million.", "a"),
                                                             chunk("A much longer second chunk " * 5, "b")]),
            patch.object(g, "_stage_rerank", side_effect=lambda q, c, k: c[:k]),
            patch.object(g, "_stage_generate", return_value="Revenue was EUR 412.5 million [1]."),
            patch.object(g, "_web_search", None),
            patch.object(g, "_local_recall_is_weak", return_value=False),
            patch.object(g, "_context_builder", builder),
            patch.object(g, "_policies", store),
        ]
        [s.start() for s in stubs]
        try:
            contexts: list[str] = []
            principal = Principal(user_id="alice", tenant_id="eq", clearance=3, scopes=frozenset({"rag:query"}))
            response, _ = g._answer_query(g.QueryRequest(query="Revenue?"), principal, contexts_out=contexts)
        finally:
            [s.stop() for s in reversed(stubs)]

        assert contexts == ["Revenue was EUR 412.5 million."]
        assert "text" not in json.dumps(response.sources)  # chunk text still never leaves via the API


class TestDataset:
    def test_bad_lines_are_reported_with_their_line_number(self, tmp_path):
        path = tmp_path / "d.jsonl"
        path.write_text('{"question": "ok"}\n\n{"question": ""}\n')
        with pytest.raises(rr.DatasetError, match=r"d.jsonl:3: 'question'"):
            rr.load_jsonl(path, required=("question",))
        path.write_text("{not json}\n")
        with pytest.raises(rr.DatasetError, match=r"d.jsonl:1: invalid JSON"):
            rr.load_jsonl(path, required=("question",))

    def test_the_shipped_sample_dataset_loads_with_references(self):
        samples = rr.load_jsonl(rr.DEFAULT_DATASET, required=("question",))
        assert len({s["id"] for s in samples}) == len(samples)
        assert rr.select_metrics(list(rr.ALL_METRICS), samples) == list(rr.ALL_METRICS)


class TestMetricSelection:
    def test_reference_metrics_are_dropped_unless_every_sample_has_a_reference(self):
        records = [{"reference": "x"}, {"reference": "  "}]
        assert rr.select_metrics(["faithfulness", "context_recall", "answer_relevancy"], records) == [
            "faithfulness", "answer_relevancy"]

    def test_unknown_metric_is_rejected(self):
        with pytest.raises(rr.DatasetError, match="bleu"):
            rr.select_metrics(["bleu"], [{"reference": "x"}])

    def test_score_columns_are_found_even_with_a_ragas_mode_suffix(self):
        columns = ["user_input", "faithfulness", "factual_correctness(mode=f1)"]
        assert rr._metric_column("faithfulness", columns) == "faithfulness"
        assert rr._metric_column("factual_correctness", columns) == "factual_correctness(mode=f1)"
        assert rr._metric_column("context_recall", columns) is None


class TestThresholds:
    def test_below_minimum_and_unscored_metrics_fail(self):
        summary = rr.summarize(
            [{"id": "1", "pipeline": {"grounded": True}}, {"id": "2", "error": "boom"}],
            [{"id": "1", "faithfulness": 0.6, "context_recall": None}],
            ["faithfulness", "context_recall"],
        )
        assert summary["pipeline_errors"] == 1
        assert summary["metrics"]["context_recall"] == {"mean": None, "scored": 0, "failed": 1}
        assert rr.check_thresholds(summary, {"faithfulness": 0.5}) == []
        assert rr.check_thresholds(summary, {"faithfulness": 0.8, "context_recall": 0.1}) == [
            "faithfulness: 0.600 < 0.8", "context_recall: no score (minimum 0.1)"]

    @pytest.mark.parametrize("text", ["faithfulness", "bleu=0.5", "faithfulness=high"])
    def test_malformed_thresholds_are_rejected(self, text):
        with pytest.raises(Exception):
            rr.parse_threshold(text)


class TestCli:
    def test_rescoring_saved_responses_writes_scores_and_gates_on_minimums(self, tmp_path, monkeypatch):
        responses = tmp_path / "responses.jsonl"
        responses.write_text(json.dumps({
            "id": "q1", "user_input": "Revenue?", "response": "EUR 412.5 million [1].",
            "retrieved_contexts": ["Revenue was EUR 412.5 million."], "reference": "EUR 412.5 million.",
            "pipeline": {"grounded": True, "generation_attempts": 1},
        }) + "\n")
        score = MagicMock(return_value=[{"id": "q1", "faithfulness": 0.5}])
        monkeypatch.setattr(rr, "score_records", score)

        code = rr.main(["--responses", str(responses), "--out", str(tmp_path / "out"),
                        "--metrics", "faithfulness", "--min", "faithfulness=0.9"])

        assert code == 1
        assert score.call_args.args[1] == ["faithfulness"]
        summary = json.loads((tmp_path / "out" / "summary.json").read_text())
        assert summary["metrics"]["faithfulness"]["mean"] == 0.5
        assert summary["pipeline"]["grounded_rate"] == 1.0

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from nextlab.config import ConfigError, read_jsonl, write_json, write_jsonl
from nextlab.evaluation import AnswerArmConfig, EvalConfig, EvaluationPipeline, RetrievalArmConfig, grading
from nextlab.evaluation.answers import compare_answer_arms, paired_bootstrap_ci, run_answer_arm
from nextlab.evaluation.cli import main
from nextlab.evaluation.retrieval import compute_retrieval_metrics, evaluate_retrieval_arms, load_benchmark_questions


def _question(qid, *, facts=("21",), gold=("river",), split="dev"):
    return {
        "qid": qid,
        "question": f"Question {qid}",
        "split": split,
        "question_type": "multi_hop" if len(gold) > 1 else "single_hop",
        "answerable": bool(facts),
        "required_facts": [{"fact": fact, "any_of": [fact]} for fact in facts],
        "gold_chunk_ids": list(gold),
    }


def test_packaged_grader_matches_standalone():
    path = Path(__file__).resolve().parents[1] / "eval" / "grade_answers.py"
    spec = importlib.util.spec_from_file_location("standalone_grader", path)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    questions = [
        _question("full", facts=("21", "Tempe"), gold=("river", "city")),
        _question("partial", facts=("21", "Tempe")),
        _question("negated"),
        _question("refused", facts=(), gold=()),
        _question("salad"),
        _question("citation"),
        _question("failed"),
        _question("truncated"),
        _question("missing"),
    ]
    sources = [{"id": "S1", "chunk_id": "river"}, {"id": "S2", "chunk_id": "city"}]
    predictions = [
        {"qid": "full", "answer": "Tempe had twenty-one [S1] [S2].", "sources": sources},
        {"qid": "partial", "answer": "There were twenty-one.", "sources": []},
        {"qid": "negated", "answer": "There were not twenty-one.", "sources": []},
        {"qid": "refused", "answer": "The sources do not specify this.", "sources": sources},
        {"qid": "salad", "answer": "19 20 21 22 23", "sources": []},
        {"qid": "citation", "answer": "There were 21 [S7].", "sources": sources},
        {"qid": "failed", "status": "timeout", "answer": "21"},
        {"qid": "truncated", "status": "truncated", "answer": "21"},
    ]
    result = grading.grade_rows(questions, predictions)
    assert result == legacy.grade_rows(questions, predictions)
    assert result["summary"]["strict_overall_rate"] == pytest.approx(3 / 9)
    assert result["summary"]["errors_total"] == 3
    rows = {row["qid"]: row for row in result["rows"]}
    assert rows["full"]["citation_gold_all"] is True
    assert rows["citation"]["citation_valid"] is False
    assert "Strict overall" in grading.render_markdown(result)


@pytest.mark.parametrize(
    ("questions", "predictions", "message"),
    [
        ([_question(1), _question("1")], [], "duplicate question qid"),
        ([_question("q")], [{"qid": "q"}, {"qid": "q"}], "duplicate answer qid"),
        ([_question("q")], [{"qid": "unrelated"}], "unexpected answer qid"),
    ],
)
def test_grader_rejects_ambiguous_qids(questions, predictions, message):
    with pytest.raises(grading.GraderError, match=message):
        grading.grade_rows(questions, predictions)


def test_retrieval_hybrid_dense_and_bm25(tmp_path):
    from nextlab.rag import RagConfig, RagPipeline
    from nextlab.rag.adapters import HashingEmbedder

    dataset = tmp_path / "corpus"
    rag_dir = tmp_path / "index"
    documents = [
        {"doc_id": "river", "text": "Indigo River opened in Tempe in 2022."},
        {"doc_id": "sky", "text": "The telescope guide describes star maps."},
    ]
    write_jsonl(dataset / "documents.jsonl", documents)
    write_jsonl(dataset / "chunks.jsonl", [{**doc, "chunk_id": doc["doc_id"]} for doc in documents])
    write_jsonl(dataset / "provenance.jsonl", [{"doc_id": doc["doc_id"]} for doc in documents])
    write_jsonl(dataset / "review/correction-ledger.jsonl", [])
    pipeline = RagPipeline(
        RagConfig(tmp_path, dataset_dir=dataset, rag_dir=rag_dir, embedder="hashing", embedding_dim=96),
        embedder=HashingEmbedder(96),
    )
    pipeline.build_index()

    questions = [
        {**_question("q2", gold=("sky",)), "question": documents[1]["text"]},
        _question("no-gold", facts=(), gold=()),
        {**_question("q1"), "question": documents[0]["text"]},
    ]
    modes = ("hybrid", "dense", "bm25")
    arms = [
        RetrievalArmConfig(
            mode, retrieval_mode=mode, embedder="hashing", embedding_dim=96, rag_dir=rag_dir, dataset_dir=dataset,
        )
        for mode in modes
    ]

    def dense_retriever(text, arm):
        return pipeline.search(text, top_k=arm.top_k, retrieval_mode=arm.retrieval_mode)

    output = tmp_path / "out"
    result = evaluate_retrieval_arms(
        questions, arms, pipelines={"hybrid": pipeline, "dense": dense_retriever}, repo_root=tmp_path, output_dir=output,
    )
    assert result["baseline_arm"] == "hybrid"
    assert result["n_questions"] == 2
    for mode in modes:
        metrics = result["arms"][mode]
        assert metrics["overall"]["mrr"] == 1.0
        assert metrics["by_type"]["single_hop"]["hit10"] == 1.0
        assert metrics["overall"]["mean_latency_ms"] >= 0.0
        rows = read_jsonl(output / "retrieval" / f"{mode}.jsonl")
        assert [(row["qid"], row["hits"][0]) for row in rows] == [("q2", "sky"), ("q1", "river")]
    assert result["paired_deltas"]["dense"] == {"hit5": 0.0, "hit10": 0.0, "mrr": 0.0, "n_paired": 2}
    assert json.loads((output / "retrieval-comparison.json").read_text()) == result
    markdown = (output / "retrieval-comparison.md").read_text()
    assert "| bm25 | All | 2 |" in markdown
    assert "## Paired deltas vs hybrid" in markdown


def test_retrieval_metrics_hit_depth_and_full_multi_chunk_recall():
    rows = [
        {"gold": ["a", "b", "a"], "hits": ["x"] * 5 + ["a", "b"], "latency_ms": 10},
        {"gold": ["c", "d"], "hits": ["d"], "latency_ms": 20},
    ]
    assert compute_retrieval_metrics(rows, k=5) == {
        "n": 2, "hit5": 0.5, "hit10": 1.0, "recall10": 0.75, "mrr": 0.5,
        "multi_n": 2, "both10": 0.5, "mean_latency_ms": 15.0,
    }


def test_answer_comparison_uses_every_qid(tmp_path):
    questions = [_question(qid) for qid in ("q3", "q1", "q4", "q2")]
    rag = AnswerArmConfig("rag-a", api_key="fixture-private-key")
    closed = AnswerArmConfig("closed-b", mode="closed_book")

    class StubRag:
        def answer(self, question, **kwargs):
            assert kwargs == {
                "top_k": 5, "retrieval_mode": "hybrid", "rerank": False, "prompt_style": "qwen", "clean": True,
            }
            if question == "Question q1":
                raise TimeoutError("generation timed out")
            label = "S9" if question == "Question q4" else "S1"
            return {"answer": f"21 [{label}]", "sources": [{"id": "S1", "chunk_id": "river"}]}

    class StubClosed:
        def generate(self, messages, *, temperature, top_p, max_tokens):
            assert temperature == 0.0
            assert top_p == 1.0
            assert max_tokens > 0
            assert [row["role"] for row in messages] == ["system", "user"]
            assert messages[1]["content"] in {row["question"] for row in questions}
            return "Twenty-one"

    rag_predictions = run_answer_arm(questions, rag, pipeline=StubRag())
    assert rag_predictions[1]["status"] == "error"
    assert rag_predictions[1]["elapsed_seconds"] >= 0
    assert rag_predictions[1]["sources"] == []
    assert rag_predictions[0]["cited_ids"] == ["S1"]
    closed_predictions = run_answer_arm(questions, closed, backend=StubClosed())
    closed_predictions = [row for row in reversed(closed_predictions) if row["qid"] != "q1"]
    assert all(row["sources"] == [] for row in closed_predictions)
    output = tmp_path / "comparison"
    result = compare_answer_arms(
        questions, {rag.name: rag_predictions, closed.name: closed_predictions},
        arm_configs={rag.name: rag, closed.name: closed}, output_dir=output, bootstrap_reps=300, seed=17,
    )
    assert result["arms"][rag.name]["primary_correct"] == 2
    assert result["arms"][closed.name]["primary_correct"] == 3
    delta = result["paired_deltas"][closed.name]
    assert delta["n_paired"] == 4
    assert delta["mean_delta"] == 0.25
    assert (delta["mean_delta"], delta["ci_lo"], delta["ci_hi"]) == paired_bootstrap_ci(
        [0, 0, 1, 0], reps=300, seed=17,
    )
    assert delta["significant"] is False
    manifest = (output / "manifest.json").read_text()
    assert "fixture-private-key" not in manifest
    assert json.loads(manifest)["arm_configs"][rag.name]["api_key"] == "[REDACTED]"
    assert len(json.loads(manifest)["benchmark_sha256"]) == 64
    assert read_jsonl(output / "predictions" / "closed-b.jsonl") == closed_predictions
    assert (output / "scores" / "rag-a.json").is_file()
    assert (output / "comparison.json").is_file()
    assert "| closed-b | 4 | +0.250 |" in (output / "comparison.md").read_text()


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([{"qid": "a"}, {"qid": "a"}], "duplicate answer qid"),
        ([{"qid": "b"}], "unexpected answer qid"),
    ],
)
def test_prediction_loading_and_comparison_reject_invalid_qids(tmp_path, rows, message):
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, rows)
    questions = [_question("a")]
    with pytest.raises(ValueError, match=message):
        run_answer_arm(questions, AnswerArmConfig("base", predictions_file=path))
    with pytest.raises(grading.GraderError, match=message):
        compare_answer_arms(questions, {"base": rows})


def test_benchmark_split_and_validation(tmp_path):
    questions = tmp_path / "questions.jsonl"
    write_jsonl(questions, [_question("a"), _question("a", split="test")])
    assert len(load_benchmark_questions(questions, "dev")) == 1
    with pytest.raises(ValueError, match="duplicate question"):
        load_benchmark_questions(questions)
    with pytest.raises(ValueError, match="No benchmark questions"):
        load_benchmark_questions(questions, "fresh")


def test_cli_compare_and_grade(tmp_path, capsys, monkeypatch):
    questions = tmp_path / "questions.jsonl"
    base = tmp_path / "base.jsonl"
    other = tmp_path / "other.jsonl"
    config = tmp_path / "eval.json"
    output = tmp_path / "cli"
    write_jsonl(questions, [_question("a"), _question("b"), _question("held-out", split="test")])
    write_jsonl(base, [{"qid": "a", "answer": "21"}])
    write_jsonl(other, [{"qid": "a", "answer": "21"}, {"qid": "b", "answer": "21"}])
    write_json(config, {"questions_path": "file-questions", "split": "test", "bootstrap_reps": 10})
    monkeypatch.setenv("NEXTLAB_EVAL_QUESTIONS_PATH", "env-questions")
    monkeypatch.setenv("NEXTLAB_EVAL_BOOTSTRAP_REPS", "20")

    assert main([
        "compare", "--config", str(config), "--questions", str(questions), "--split", "dev",
        "--arm", f"base={base}", "--arm", f"other={other}", "--baseline", "other",
        "--bootstrap-reps", "30", "--out-dir", str(output), "--json",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["baseline_arm"] == "other"
    assert result["bootstrap_reps"] == 30
    assert result["paired_deltas"]["base"]["mean_delta"] == -0.5
    assert result["paired_deltas"]["base"]["n_paired"] == 2

    grade_args = [
        "grade", "--questions", str(questions), "--split", "dev", "--answers", str(base),
        "--out-dir", str(output / "grade"), "--json",
    ]
    assert main(grade_args) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["summary"]["strict_overall_rate"] == 0.5
    assert read_jsonl(output / "grade" / "errors.jsonl")[0]["error_kind"] == "missing_row"
    assert main([*grade_args, "--allow-errors"]) == 0


def test_pipeline_from_predictions_and_config_validation(tmp_path):
    questions = tmp_path / "questions.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(questions, [_question("a")])
    write_jsonl(predictions, [{"qid": "a", "answer": "twenty-one"}])
    config = EvalConfig(
        questions, output_dir=tmp_path / "out",
        answer_arms=[AnswerArmConfig("recorded", predictions_file=predictions)],
    )
    assert EvaluationPipeline(config).run_answers()["arms"]["recorded"]["primary_rate"] == 1.0
    with pytest.raises(ConfigError, match="Arm names must be unique"):
        EvalConfig(questions, retrieval_arms=[RetrievalArmConfig("a"), RetrievalArmConfig("a")])
    with pytest.raises(ConfigError, match="Invalid arm name"):
        AnswerArmConfig("../outside")


def test_eval_cli_isolates_answer_arm_cross_origin_api_key(tmp_path, monkeypatch):
    from nextlab.evaluation.cli import _resolve_config, build_parser

    questions = tmp_path / "questions.jsonl"
    write_jsonl(questions, [_question("a")])
    config_path = tmp_path / "eval.json"
    write_json(
        config_path,
        {
            "questions_path": str(questions),
            "answer_arms": [
                {
                    "name": "arm1",
                    "base_url": "https://old.invalid/v1",
                    "api_key": "OLD_ARM_KEY",
                    "model": "demo",
                }
            ],
        },
    )
    monkeypatch.setenv("NEXTLAB_RAG_BASE_URL", "https://new.invalid/v1")
    monkeypatch.delenv("NEXTLAB_RAG_API_KEY", raising=False)
    monkeypatch.delenv("NEXTLAB_MODEL_PATH", raising=False)
    args = build_parser().parse_args(["answers", "--config", str(config_path)])
    resolved = _resolve_config(args)
    assert resolved.answer_arms[0].base_url == "https://new.invalid/v1"
    assert resolved.answer_arms[0].api_key is None

    monkeypatch.setenv("NEXTLAB_RAG_BASE_URL", "https://old.invalid/v1")
    resolved_same = _resolve_config(args)
    assert resolved_same.answer_arms[0].api_key == "OLD_ARM_KEY"


def test_eval_cli_preserves_mixed_backend_answer_arms(tmp_path, monkeypatch):
    from nextlab.evaluation.cli import _resolve_config, build_parser

    questions = tmp_path / "questions.jsonl"
    write_jsonl(questions, [_question("a")])
    config_path = tmp_path / "mixed.json"
    write_json(
        config_path,
        {
            "questions_path": str(questions),
            "answer_arms": [
                {"name": "local", "backend": "hf", "model_path": "weights"},
                {"name": "local_env", "backend": "hf"},
                {
                    "name": "remote",
                    "base_url": "https://old.invalid/v1",
                    "api_key": "OLD_ARM_KEY",
                    "model": "demo",
                },
            ],
        },
    )
    args = build_parser().parse_args(["answers", "--config", str(config_path)])

    monkeypatch.setenv("NEXTLAB_RAG_BASE_URL", "https://new.invalid/v1")
    monkeypatch.setenv("NEXTLAB_MODEL_PATH", "/env/weights")
    monkeypatch.delenv("NEXTLAB_RAG_API_KEY", raising=False)
    resolved = _resolve_config(args)
    by_name = {arm.name: arm for arm in resolved.answer_arms}
    assert by_name["local"].model_path == Path("weights")
    assert by_name["local"].base_url is None
    assert by_name["local_env"].model_path == Path("/env/weights")
    assert by_name["local_env"].base_url is None
    assert by_name["remote"].base_url == "https://new.invalid/v1"
    assert by_name["remote"].api_key is None
    assert by_name["remote"].model_path is None

    monkeypatch.delenv("NEXTLAB_RAG_BASE_URL", raising=False)
    resolved_model_env = _resolve_config(args)
    by_name_env = {arm.name: arm for arm in resolved_model_env.answer_arms}
    assert by_name_env["remote"].base_url == "https://old.invalid/v1"
    assert by_name_env["remote"].api_key == "OLD_ARM_KEY"
    assert by_name_env["remote"].model_path is None

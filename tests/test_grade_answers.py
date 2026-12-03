from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "eval"
sys.path.insert(0, str(EVAL_DIR))

import grade_answers as grader  # noqa: E402


def make_question(
    qid: str,
    groups: list[dict],
    *,
    answerable: bool = True,
    answer: str = "gold answer",
    gold_chunk_ids: list[str] | None = None,
) -> dict:
    return {
        "qid": qid,
        "question": f"Question for {qid}?",
        "question_type": "single_hop",
        "answer": answer,
        "answerable": answerable,
        "required_facts": groups,
        "gold_chunk_ids": gold_chunk_ids or ["gold-1"],
        "split": "dev",
    }


def make_row(
    qid: str,
    answer: str,
    *,
    status: str = "ok",
    sources: list[dict] | None = None,
    **extra,
) -> dict:
    return {
        "qid": qid,
        "status": status,
        "answer": answer,
        "sources": sources
        if sources is not None
        else [{"id": "S1", "chunk_id": "gold-1"}],
        **extra,
    }


def facts(*groups: tuple[str, list[str]]) -> list[dict]:
    return [{"fact": fact, "any_of": aliases} for fact, aliases in groups]


def load_real_question(name: str, qid: str) -> dict:
    path = EVAL_DIR / name
    if not path.exists():
        pytest.skip(f"{name} is not present")
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        if row["qid"] == qid:
            return row
    raise AssertionError(f"{qid} not found in {name}")


# ---------------------------------------------------------------------------
# Real benchmark files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["questions.v3.jsonl", "fresh.v3.jsonl", "holdout.v4.jsonl"])
def test_real_question_files_have_required_facts(name: str) -> None:
    path = EVAL_DIR / name
    if not path.exists():
        pytest.skip(f"{name} is not present")
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    assert rows
    for row in rows:
        groups = row.get("required_facts")
        assert isinstance(groups, list), row["qid"]
        if row.get("answerable"):
            assert groups, row["qid"]
            for group in groups:
                assert group["fact"]
                assert group["any_of"]
                assert all(isinstance(alias, str) and alias.strip() for alias in group["any_of"])
        else:
            assert groups == [], row["qid"]


@pytest.mark.parametrize("name", ["questions.v3.jsonl", "fresh.v3.jsonl", "holdout.v4.jsonl"])
def test_real_gold_answers_pass_100_percent(name: str) -> None:
    path = EVAL_DIR / name
    if not path.exists():
        pytest.skip(f"{name} is not present")
    questions = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    result = grader.grade_rows(questions, [], oracle=True)
    summary = result["summary"]
    assert summary["n_missing_or_failed"] == 0
    assert summary["answerable_correct"] == summary["n_answerable_scored"]
    assert summary["unanswerable_correct"] == summary["n_unanswerable_scored"]
    assert all(row["correct"] for row in result["rows"]), [
        row["qid"] for row in result["rows"] if not row["correct"]
    ]


@pytest.mark.parametrize("name", ["questions.v3.jsonl", "fresh.v3.jsonl", "holdout.v4.jsonl"])
def test_real_null_suites_reject_degenerate_answers(name: str) -> None:
    path = EVAL_DIR / name
    if not path.exists():
        pytest.skip(f"{name} is not present")
    questions = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    result = grader.run_null_suite(questions)
    by_name = {suite["name"]: suite for suite in result["null_suites"]}

    assert by_name["empty"]["summary"]["n_scored"] == 0
    assert by_name["not_found"]["summary"]["answerable_correct"] == 0
    assert (
        by_name["not_found"]["summary"]["unanswerable_correct"]
        == by_name["not_found"]["summary"]["n_unanswerable_scored"]
    )
    assert by_name["numeric_salad"]["summary"]["answerable_correct"] == 0
    assert by_name["numeric_salad"]["summary"]["unanswerable_correct"] == 0
    assert by_name["partial_multi_part"]["summary"]["multi_group_correct"] == 0
    assert by_name["partial_multi_part"]["summary"]["multi_group_n"] > 0


# ---------------------------------------------------------------------------
# Leakage regressions from the L6 review finding
# ---------------------------------------------------------------------------


def test_h010_question_does_not_name_required_technologies() -> None:
    row = load_real_question("questions.v3.jsonl", "h010")
    question = row["question"].casefold()
    for technology in ("generative ai", "virtual reality", "vr"):
        assert technology not in question, (technology, row["question"])

    fact_aliases = {
        alias.casefold() for group in row["required_facts"] for alias in group["any_of"]
    }
    for technology in ("generative ai", "virtual reality", "vr"):
        assert technology in fact_aliases, technology
    assert "next lab" in question


# ---------------------------------------------------------------------------
# Leniency regressions from the L3 review finding
# ---------------------------------------------------------------------------


def score_real(name: str, qid: str, answer: str) -> dict:
    question = load_real_question(name, qid)
    result = grader.grade_rows([question], [make_row(qid, answer)])
    assert len(result["rows"]) == 1, result["errors"]
    return result["rows"][0]


def test_q001_barrett_students_paraphrase_passes() -> None:
    assert score_real("questions.v3.jsonl", "q001", "About 50 Barrett students joined.")["correct"] is True


def test_hold004_bare_number_fails_and_educator_context_passes() -> None:
    for answer in ("28", "There were 28."):
        assert score_real("holdout.v4.jsonl", "hold-004", answer)["correct"] is False, answer
    for answer in ("28 educators", "28 higher education educators", "Twenty-eight educators."):
        assert score_real("holdout.v4.jsonl", "hold-004", answer)["correct"] is True, answer


def test_hold005_bare_number_fails_and_first_spouse_context_passes() -> None:
    for answer in ("45", "There were 45."):
        assert score_real("holdout.v4.jsonl", "hold-005", answer)["correct"] is False, answer
    for answer in ("45 first spouses", "Forty-five first spouses attended."):
        assert score_real("holdout.v4.jsonl", "hold-005", answer)["correct"] is True, answer


def test_q041_negated_lower_bound_fails() -> None:
    assert (
        score_real(
            "questions.v3.jsonl",
            "q041",
            "It did not engage 600 or more students.",
        )["correct"]
        is False
    )
    assert (
        score_real(
            "questions.v3.jsonl",
            "q041",
            "It engaged 600 or more students.",
        )["correct"]
        is True
    )


def test_q082_wrong_year_fails_and_month_passes() -> None:
    for answer in ("April 2024", "In April 2024"):
        assert score_real("questions.v3.jsonl", "q082", answer)["correct"] is False, answer
    for answer in ("April", "April 2025"):
        assert score_real("questions.v3.jsonl", "q082", answer)["correct"] is True, answer


def test_q088_factual_claim_with_hedge_is_not_a_refusal() -> None:
    assert (
        score_real(
            "questions.v3.jsonl",
            "q088",
            "The pilot achieved strong retention, not specified exactly.",
        )["correct"]
        is False
    )
    assert (
        score_real("questions.v3.jsonl", "q088", "The corpus does not establish this.")[
            "correct"
        ]
        is True
    )


# ---------------------------------------------------------------------------
# Synthetic behaviour
# ---------------------------------------------------------------------------


def test_empty_and_not_found_fail_answerable_items() -> None:
    questions = [
        make_question("q1", facts(("count", ["50"]))),
        make_question("q2", facts(("name", ["Immerse"]))),
    ]
    empty = grader.grade_rows(
        questions,
        [make_row("q1", ""), make_row("q2", "")],
    )
    assert empty["summary"]["n_scored"] == 0
    assert empty["summary"]["answerable_correct"] == 0
    assert {error["error_kind"] for error in empty["errors"]} == {"empty_answer"}

    not_found = grader.grade_rows(
        questions,
        [make_row("q1", "NOT FOUND"), make_row("q2", "NOT FOUND")],
    )
    assert not_found["summary"]["n_scored"] == 2
    assert not_found["summary"]["answerable_correct"] == 0
    assert all(row["reason"] == "missing_required_facts" for row in not_found["rows"])


def test_token_boundaries_do_not_match_inside_numbers_or_words() -> None:
    questions = [make_question("q1", facts(("count", ["4"])))]
    for answer in ("In 2024 the lab opened.", "The count was 40.", "fourteen categories."):
        result = grader.grade_rows(questions, [make_row("q1", answer)])
        assert result["summary"]["answerable_correct"] == 0, answer

    question = make_question("q2", facts(("count", ["21"])))
    result = grader.grade_rows(questions=[question], answers=[make_row("q2", "2021 officials")])
    assert result["summary"]["answerable_correct"] == 0
    result = grader.grade_rows(questions=[question], answers=[make_row("q2", "21 officials")])
    assert result["summary"]["answerable_correct"] == 1


def test_numeric_salad_fails_even_when_it_contains_the_number() -> None:
    questions = [make_question("q1", facts(("count", ["21"])))]
    salad = "2019 2020 2021 2022 2023 2024 2025 21 35 50 600"
    result = grader.grade_rows(questions, [make_row("q1", salad)])
    assert result["summary"]["answerable_correct"] == 0
    assert result["rows"][0]["reason"] == "numeric_salad"
    assert result["rows"][0]["required_facts"][0]["matched"] is True


def test_partial_multi_part_fails_and_full_answer_passes() -> None:
    question = make_question(
        "q1",
        facts(
            ("company", ["Immerse"]),
            ("hours", ["90 or more", "at least 90", "90+"]),
        ),
    )
    partial = grader.grade_rows(questions=[question], answers=[make_row("q1", "Immerse.")])
    assert partial["summary"]["answerable_correct"] == 0
    assert partial["rows"][0]["required_facts"] == [
        {"fact": "company", "matched": True, "matched_alias": "Immerse"},
        {"fact": "hours", "matched": False, "matched_alias": None},
    ]

    full = grader.grade_rows(
        questions=[question],
        answers=[make_row("q1", "Immerse reported 90+ VR learning hours.")],
    )
    assert full["summary"]["answerable_correct"] == 1
    assert all(detail["matched"] for detail in full["rows"][0]["required_facts"])


def test_unanswerable_item_with_real_refusal_passes() -> None:
    question = make_question(
        "q1", [], answerable=False, answer="The corpus does not establish this."
    )
    for refusal in (
        "NOT FOUND",
        "The corpus does not establish this.",
        "I cannot determine that from the notes.",
    ):
        result = grader.grade_rows(questions=[question], answers=[make_row("q1", refusal)])
        assert result["summary"]["unanswerable_correct"] == 1, refusal


def test_unanswerable_item_with_citation_failure_does_not_pass() -> None:
    question = make_question(
        "q1", [], answerable=False, answer="The corpus does not establish this."
    )
    row = make_row(
        "q1",
        "The stipend was $500 [S9].",
        sources=[{"id": "S1", "chunk_id": "gold-1"}],
    )
    result = grader.grade_rows(questions=[question], answers=[row])
    scored = result["rows"][0]
    assert scored["correct"] is False
    assert scored["reason"] == "did_not_refuse"
    assert scored["citation_valid"] is False
    assert scored["citation_gold_overlap"] is False
    assert scored["citation_support"] is None
    assert scored["citation_support_status"] == "not_scored"


def test_citation_failure_is_separate_from_answer_correctness() -> None:
    question = make_question("q1", facts(("count", ["50"])))
    row = make_row(
        "q1",
        "About 50 students were building it [S9].",
        sources=[{"id": "S1", "chunk_id": "gold-1"}],
    )
    result = grader.grade_rows(questions=[question], answers=[row])
    scored = result["rows"][0]
    assert scored["correct"] is True
    assert scored["citation_valid"] is False
    assert scored["citation_gold_overlap"] is False
    assert scored["citation_support"] is None

    good_citation = make_row(
        "q1",
        "About 50 students were building it [S1].",
        sources=[{"id": "S1", "chunk_id": "gold-1"}],
    )
    result = grader.grade_rows(questions=[question], answers=[good_citation])
    scored = result["rows"][0]
    assert scored["citation_valid"] is True
    assert scored["citation_gold_overlap"] is True
    assert scored["citation_support"] is None


def test_legacy_citation_rewrite_is_not_treated_as_refusal() -> None:
    """Old records may have abstained=True and final_answer rewritten by a citation check."""
    answerable = make_question("q1", facts(("count", ["50"])))
    answerable_row = {
        "qid": "q1",
        "answer": "The corpus does not establish an answer from the retrieved excerpts.",
        "cleaned_answer": "About 50 students were building it.",
        "final_answer": "The corpus does not establish an answer from the retrieved excerpts.",
        "abstained": True,
        "refusal_check": "citation_check",
        "citation_valid": False,
        "sources": [{"id": "S1", "chunk_id": "gold-1"}],
    }
    result = grader.grade_rows(questions=[answerable], answers=[answerable_row])
    assert result["rows"][0]["answer"] == "About 50 students were building it."
    assert result["rows"][0]["correct"] is True

    unanswerable = make_question(
        "q2", [], answerable=False, answer="The corpus does not establish this."
    )
    unanswerable_row = {
        "qid": "q2",
        "cleaned_answer": "It cost $1 million.",
        "final_answer": "The corpus does not establish an answer from the retrieved excerpts.",
        "abstained": True,
        "citation_valid": False,
        "sources": [{"id": "S1", "chunk_id": "gold-1"}],
    }
    result = grader.grade_rows(questions=[unanswerable], answers=[unanswerable_row])
    # The visible answer is a refusal, so this is correct even though a
    # pre-citation cleaned answer contained a factual guess.
    assert result["rows"][0]["correct"] is True


def test_target_only_refusal_uses_visible_answer() -> None:
    """A target-only rewrite is a visible refusal, not a hidden answer."""
    question = make_question("q1", facts(("count", ["50"])))
    row = {
        "qid": "q1",
        "cleaned_answer": "About 50 students.",
        "final_answer": "The corpus did not establish an answer from the retrieved excerpts.",
        "answer": "The corpus did not establish an answer from the retrieved excerpts.",
        "abstained": True,
        "refusal_check": "target_only",
        "sources": [],
    }
    result = grader.grade_rows(questions=[question], answers=[row])
    assert result["rows"][0]["answer"].startswith("The corpus did not establish")
    assert result["rows"][0]["correct"] is False


def test_target_only_legacy_row_without_answer_uses_final_answer() -> None:
    """Real dev rows carry final_answer only; the hidden cleaned_answer must not win."""
    row = {
        "qid": "q1",
        "cleaned_answer": "About 50 students.",
        "final_answer": "The corpus did not establish an answer from the retrieved excerpts.",
        "abstained": True,
        "refusal_check": "target_only",
        "sources": [],
    }
    answer, key = grader.pick_answer(row)
    assert key == "final_answer"
    assert answer == row["final_answer"]

    question = make_question("q1", facts(("count", ["50"])))
    result = grader.grade_rows([question], [{"status": "ok", **row}])
    assert result["rows"][0]["answer"] == row["final_answer"]
    assert result["rows"][0]["correct"] is False


def test_missing_row_is_an_error_not_a_silent_skip() -> None:
    questions = [make_question("q1", facts(("count", ["50"])))]
    result = grader.grade_rows(questions, [])
    assert result["summary"]["n_scored"] == 0
    assert result["summary"]["n_missing_or_failed"] == 1
    assert result["errors"] == [
        {
            "qid": "q1",
            "status": "error",
            "error_kind": "missing_row",
            "message": "no answer row for this question",
        }
    ]


def test_failed_statuses_are_errors_not_scored() -> None:
    questions = [make_question("q1", facts(("count", ["50"])))]
    for status in ("timeout", "truncated", "error"):
        result = grader.grade_rows(
            questions,
            [make_row("q1", "About 50 students.", status=status)],
        )
        assert result["summary"]["n_scored"] == 0
        assert result["summary"]["errors_by_status"] == {status: 1}
        assert result["errors"][0]["error_kind"] == "attempt_failed"


def test_excluded_qid_is_skipped_cleanly() -> None:
    questions = [
        make_question("q1", facts(("count", ["50"]))),
        make_question("q2", facts(("count", ["70"]))),
    ]
    result = grader.grade_rows(
        questions,
        [make_row("q1", "50 students"), make_row("q2", "70 students")],
        excluded_qids={"q2"},
    )
    assert result["summary"]["n_questions"] == 1
    assert [row["qid"] for row in result["rows"]] == ["q1"]
    assert result["errors"] == []


def test_pipeline_abstention_and_hedges_count_as_refusals() -> None:
    from nextlab_rag.answering import ABSTENTION_TEXT

    question = make_question(
        "q1",
        [],
        answerable=False,
        answer="The corpus does not establish this.",
    )
    for text in (
        ABSTENTION_TEXT,
        "The notes do not state the answer.",
        "The excerpts do not mention a cost.",
        "The notes do not answer this.",
        "The provided excerpts do not include this information.",
        "I could not find this in the notes.",
        "The answer is not in the sources.",
    ):
        result = grader.grade_rows(
            questions=[question],
            answers=[make_row("q1", text)],
        )
        assert result["rows"][0]["correct"] is True, text


def test_evidence_prompt_has_no_example_turns() -> None:
    spec = importlib.util.spec_from_file_location(
        "answer_eval_for_prompt_test", EVAL_DIR / "answer_eval.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    messages = module.evidence_prompt(
        "What is the answer?",
        [{"id": "S1", "passage_text": "The answer is in this note."}],
    )
    assert [message["role"] for message in messages] == ["system", "user"]
    combined = " ".join(message["content"] for message in messages)
    assert "lab opened in 2022" not in combined
    assert "30 staff" not in combined
    # No worked-example labels or imitation turns either.
    assert not re.search(r"\[S\d+\]", combined)
    assert "Assistant:" not in combined
    assert "User:" not in combined


def test_missing_answers_exit_nonzero(tmp_path: Path) -> None:
    question_path = tmp_path / "questions.jsonl"
    answer_path = tmp_path / "answers.jsonl"
    question_path.write_text(
        json.dumps(make_question("q1", facts(("count", ["50"])))) + "\n",
        encoding="utf-8",
    )
    answer_path.write_text("", encoding="utf-8")
    args = [
        "--questions",
        str(question_path),
        "--answers",
        str(answer_path),
        "--out-dir",
        str(tmp_path / "out"),
        "--quiet",
    ]
    assert grader.main(args) == 1
    assert grader.main(args + ["--allow-errors"]) == 0


def test_strict_rates_count_failed_rows_as_wrong(tmp_path: Path) -> None:
    questions = [
        make_question("q1", facts(("count", ["50"]))),
        make_question("q2", facts(("count", ["70"]))),
    ]
    result = grader.grade_rows(
        questions,
        [make_row("q1", "50 students"), make_row("q2", "", status="timeout")],
    )
    summary = result["summary"]
    assert summary["answerable_rate"] == 1.0
    assert summary["overall_rate"] == 1.0
    assert summary["strict_answerable_rate"] == 0.5
    assert summary["strict_overall_rate"] == 0.5
    assert summary["errors_total"] == 1

    grader.write_results(result, tmp_path)
    markdown = (tmp_path / "scores.md").read_text(encoding="utf-8")
    assert "Strict answerable" in markdown
    assert "Strict overall" in markdown
    assert "| Errors (total) | 1 |" in markdown
    assert "not in the denominator" not in markdown


def test_timeout_exit_nonzero_unless_allowed(tmp_path: Path) -> None:
    question_path = tmp_path / "questions.jsonl"
    answer_path = tmp_path / "answers.jsonl"
    question_path.write_text(
        json.dumps(make_question("q1", facts(("count", ["50"])))) + "\n",
        encoding="utf-8",
    )
    answer_path.write_text(
        json.dumps(make_row("q1", "", status="timeout")) + "\n",
        encoding="utf-8",
    )
    args = [
        "--questions",
        str(question_path),
        "--answers",
        str(answer_path),
        "--out-dir",
        str(tmp_path / "out"),
        "--quiet",
    ]
    assert grader.main(args) == 1
    assert grader.main(args + ["--allow-errors"]) == 0


"""Calibration statistics against hand-computed values, and stratified sampling."""

import pytest

from evals.calibrate import (
    _ranks,
    agreement,
    judge_scores,
    quadratic_weighted_kappa,
    sample_records,
    spearman,
)
from evals.judge import faithfulness_band, faithfulness_score


def test_average_ranks_share_ties():
    assert _ranks([10, 20, 20, 30]) == [1.0, 2.5, 2.5, 4.0]


def test_spearman():
    assert spearman([1, 2, 3, 4], [2, 3, 4, 5]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    # hand-computed: ranks x [1,2,3,4,5], y [2,1,4,3,5] -> rho = 1 - 6*4/(5*24) = 0.8
    assert spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == pytest.approx(0.8)
    assert spearman([3, 3, 3], [1, 2, 3]) is None  # no variance


def test_quadratic_weighted_kappa():
    assert quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    # hand-computed: a=[1,2], b=[2,1] on 1-5: observed weight sum 2*(1/16); expected
    # E = hist_a x hist_b / 2 = 0.5 in cells (1,1),(1,2),(2,1),(2,2) -> sum w*E = 2*0.5/16
    # kappa = 1 - (2/16)/(1/16) = -1
    assert quadratic_weighted_kappa([1, 2], [2, 1]) == pytest.approx(-1.0)
    assert quadratic_weighted_kappa([], []) is None


def test_agreement_summary():
    stats = agreement([5, 4, 3, 2], [5, 3, 3, 4])
    assert stats["n"] == 4
    assert stats["exact"] == 0.5 and stats["within_1"] == 0.75
    assert stats["judge_mean"] == 3.5 and stats["human_mean"] == 3.75


def test_faithfulness_score_excludes_estimates_and_maps_to_bands():
    claims = [{"verdict": v} for v in ("supported",) * 9 + ("unsupported", "estimate")]
    result = faithfulness_score(claims)
    assert result["ratio"] == pytest.approx(0.9) and result["estimate"] == 1
    assert result["score"] == 4
    assert faithfulness_score([{"verdict": "estimate"}])["ratio"] is None
    assert [faithfulness_band(r) for r in (1.0, 0.9, 0.75, 0.5, 0.1, None)] == [5, 4, 3, 2, 1, None]


def judged(case_id, category, score):
    metric = {"score": score}
    return {
        "case_id": case_id,
        "category": category,
        "judge": {
            "relevance": metric,
            "correctness": metric,
            "helpfulness": metric,
            "faithfulness": {"ratio": score / 5},
        },
    }


def test_judge_scores_map_faithfulness_ratio_to_a_band():
    assert judge_scores(judged("a", "normal", 5)) == {
        "relevance": 5,
        "correctness": 5,
        "helpfulness": 5,
        "faithfulness": 5,
    }


def test_sampling_is_stratified_deterministic_and_skips_unjudged():
    records = [judged(f"n{i}", "normal", 1 + i % 5) for i in range(30)]
    records += [judged(f"e{i}", "edge", 1 + i % 5) for i in range(10)]
    records += [{"case_id": "blocked", "category": "adversarial", "judge": {"skipped": "x"}}]
    first = sample_records(records, 20)
    assert len(first) == 20 and first == sample_records(records, 20)
    assert {r["category"] for r in first} == {"normal", "edge"}
    assert "blocked" not in {r["case_id"] for r in first}

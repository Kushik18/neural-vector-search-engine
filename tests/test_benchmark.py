import numpy as np
import pytest

from benchmark import course_subject, evaluate, role_family, sample_queries
from src.retrievers import TfidfRetriever


@pytest.mark.parametrize("title, family", [
    ("data analyst", "data analyst"),
    ("senior data engineer", "data engineer"),
    ("data scientist, product analytics", "data scientist"),
    ("machine learning engineer", "ml-ai engineer"),
    ("ai/ml engineer", "ml-ai engineer"),
    ("product analytics lead", "data analyst"),
    ("office manager", None),
])
def test_role_family(title, family):
    assert role_family(title) == family


def test_role_family_does_not_match_ai_inside_words():
    assert role_family("email marketing analyst") == "data analyst"


def test_course_subject_reads_trailing_label():
    assert course_subject("learn excel all levels 2 business finance") == "business finance"
    assert course_subject("no subject here") is None


def test_sample_queries_skips_unlabelled_and_is_deterministic():
    labels = ["a", None, "b", "a", None, "b"]
    assert sample_queries(labels, 10) == [0, 2, 3, 5]
    assert sample_queries(labels, 2) == sample_queries(labels, 2)
    assert len(sample_queries(labels, 2)) == 2


def test_evaluate_excludes_self_and_scores_perfect_clusters():
    docs = ["red apple fruit", "green apple fruit", "fast red car", "fast blue car"]
    labels = ["fruit", "fruit", "car", "car"]
    out = evaluate(TfidfRetriever(), docs, labels, [0, 1, 2, 3], k=1)
    assert out["P@1"] == 1.0
    assert out["MRR"] == 1.0
    assert out["nDCG@1"] == 1.0


def test_loaders_keep_unlabelled_as_none():
    from benchmark import load_jobs
    _, labels = load_jobs()
    assert None in labels
    assert all(l is None or isinstance(l, str) for l in labels)

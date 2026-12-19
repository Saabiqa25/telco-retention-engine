from src.advisor import answer_question


def test_page_help_is_grounded():
    ans = answer_question(
        "Explain this page",
        "Executive Overview",
    )
    assert "management summary" in ans.lower()


def test_customer_lookup_exact_and_no_fallback():
    ans = answer_question(
        "Tell me why customer 1400-MMYXY was selected",
        "Customer Explorer",
    )
    assert "1400-MMYXY" in ans
    assert "selected" in ans.lower()


def test_unknown_customer_not_substituted():
    ans = answer_question(
        "Tell me about customer 9999-ZZZZZ",
        "Customer Explorer",
    )
    assert "cannot find" in ans.lower()
    assert "will not substitute" in ans.lower()


def test_outcome_boundary_is_explicit():
    ans = answer_question(
        "Did the intervention work and was the offer accepted?",
        "Executive Overview",
    )
    assert "cannot know" in ans.lower()
    assert "post-intervention" in ans.lower()


def test_metric_explanation():
    ans = answer_question(
        "What does lift mean?",
        "Model Performance",
    )
    assert "lift" in ans.lower()
    assert "overall population" in ans.lower()
from pathlib import Path
import re


def test_no_legacy_hardcoded_metric_values_in_streamlit_files():
    files = [Path("app.py"), *Path("pages").glob("*.py")]
    content = "\n".join(p.read_text(encoding="utf-8") for p in files)
    stale_values = ["101.87", "12,967.53", "12,968", "11,018.29", "161 actual churners", "0.8457"]
    for value in stale_values:
        assert value not in content, f"Stale historical metric remains in Streamlit code: {value}"


def test_no_rule_based_xai_claims_in_streamlit_customer_explorer():
    content = Path("pages/5_Customer_Explorer.py").read_text(encoding="utf-8")
    assert "sample_customers[0]" not in content
    assert "historically correlated" not in content


def test_all_eight_streamlit_pages_exist():
    pages = sorted(Path("pages").glob("*.py"))
    assert len(pages) == 8

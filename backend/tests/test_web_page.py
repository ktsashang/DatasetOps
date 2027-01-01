from fastapi.testclient import TestClient

from main import app


def test_web_page_is_served():
    response = TestClient(app).get("/app")

    assert response.status_code == 200
    assert "Train and save model" in response.text


def test_page_starts_without_a_target_and_cannot_train():
    page = TestClient(app).get("/app").text

    assert '<option value="" disabled selected>Select target column</option>' in page
    assert '<select id="target" disabled>' in page
    assert '<button id="save" disabled>' in page


def test_plan_table_shows_which_columns_need_review():
    page = TestClient(app).get("/app").text

    assert '"Needs review"' in page
    assert "c.needs_review" in page and "c.review_reason" in page


def test_page_can_reset_or_retry_the_column_choices():
    page = TestClient(app).get("/app").text

    assert '<button id="reset" hidden>Reset to recommended</button>' in page
    assert '<button id="retry" hidden>Try again</button>' in page


def test_page_uses_the_plan_fields_and_never_reads_reason_texts():
    page = TestClient(app).get("/app").text

    for field in ("can_change", "user_choice", "blocked_reason", "general_warnings"):
        assert f".{field}" in page
    assert "plan.warnings" not in page


def test_page_shows_the_columns_of_a_failed_plan_and_the_date_formats():
    page = TestClient(app).get("/app").text

    assert "error.columns" in page
    assert "result.date_formats" in page and "read as" in page

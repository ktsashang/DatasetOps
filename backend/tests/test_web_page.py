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

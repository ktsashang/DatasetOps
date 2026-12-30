from fastapi.testclient import TestClient

from main import app


def test_web_page_is_served():
    response = TestClient(app).get("/app")

    assert response.status_code == 200
    assert "Train and save model" in response.text

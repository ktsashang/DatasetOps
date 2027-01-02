"""The page trains saved datasets in the background and shows their runs."""

from fastapi.testclient import TestClient

from main import app


def page():
    return TestClient(app).get("/app").text


def test_page_uses_runs_for_saved_datasets_and_direct_training_for_files():
    assert 'call("/runs", {' in page()
    assert 'send("save-model"' in page()


def test_page_has_a_table_of_recent_runs():
    assert "<h3>Recent runs</h3>" in page() and 'id="runs"' in page()
    for field in ("status", "current_step", "target_column", "best_model", "score", "error"):
        assert f"r.{field}" in page()


def test_page_shows_the_whole_result():
    for field in ("leaderboard", "metrics", "simple_guess_metrics", "warnings"):
        assert f"run.{field}" in page()


def test_page_says_that_the_connection_was_lost():
    assert "Connection lost. Trying again" in page()

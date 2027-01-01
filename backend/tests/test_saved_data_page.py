"""The web page lists saved datasets and models and asks before it deletes them."""

from fastapi.testclient import TestClient

from main import app


def page():
    return TestClient(app).get("/app").text


def test_page_lists_saved_datasets_and_saves_only_on_request():
    assert '<button id="keep" hidden>Save dataset</button>' in page()
    assert 'id="datasets"' in page()


def test_models_are_chosen_from_a_list_instead_of_typing_an_id():
    assert 'id="models"' in page()
    assert 'id="model" type="text"' not in page() and "model ID" not in page()
    for field in ("target_column", "model_type", "score", "created_at", "file_size_bytes"):
        assert f"m.{field}" in page()
    assert "details unknown" in page()


def test_both_deletes_ask_first_and_say_that_the_history_is_kept():
    assert page().count("confirm(") == 1  # one shared function asks for both
    assert "The run history is kept." in page()
    assert page().count("deleteButton(") == 3  # its definition, datasets and models

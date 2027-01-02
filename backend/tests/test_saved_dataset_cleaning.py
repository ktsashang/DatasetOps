"""Saved datasets can be checked and cleaned by their ID. They never change."""

import pytest

from services import dataset_store
from tests.test_cleaned_csv import CSV, post
from tests.test_saved_datasets import UNKNOWN_IDS, client, files, listed, saved_id

REQUESTS = [
    ("find-duplicates", {}), ("remove-duplicates", {"approved": "true"}),
    ("recommend-cleaning", {"target_column": "plan"}),
    ("apply-cleaning", {"target_column": "plan", "approved_columns": "qty"}),
]


@pytest.mark.parametrize("path, fields", REQUESTS)
def test_saved_dataset_gets_the_same_answer_as_its_file_and_does_not_change(path, fields):
    dataset_id = saved_id(CSV.encode())
    before = listed()

    response = client.post(f"/datasets/{dataset_id}/{path}", data=fields)

    assert response.status_code == 200, response.text
    assert response.json() == {**post(path, CSV, **fields), "filename": "my file.csv"}
    assert listed() == before and files() == [f"{dataset_id}.csv"]
    assert (dataset_store.DATASET_DIR / files()[0]).read_bytes() == CSV.encode()


@pytest.mark.parametrize("path, fields", [
    ("remove-duplicates", {"approved": "false"}), ("recommend-cleaning", {"target_column": "nope"}),
    ("apply-cleaning", {"target_column": "plan", "approved_columns": "plan"}),
])
def test_refused_request_explains_why(path, fields):
    response = client.post(f"/datasets/{saved_id(CSV.encode())}/{path}", data=fields)

    assert response.status_code == 400 and response.json()["detail"]


@pytest.mark.parametrize("path, fields", REQUESTS)
@pytest.mark.parametrize("dataset_id", UNKNOWN_IDS[:2])
def test_unknown_dataset_is_not_found(path, fields, dataset_id):
    assert client.post(f"/datasets/{dataset_id}/{path}", data=fields).status_code == 404

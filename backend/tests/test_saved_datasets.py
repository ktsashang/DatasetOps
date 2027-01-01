"""Save, list, view, delete and train on datasets that stay on the server."""

import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, text

from main import app
from services import database, dataset_store, predictor
from services.database import write_session
from tests.test_model_trainer import make_data

client = TestClient(app)
CSV = b"name,plan\r\nAsha,None\r\nRavi,\"a, b\"\r\n"
UNKNOWN_IDS = ["0" * 32, "abc", "A" * 32, "0" * 33, "..%2F..%2Fsecret", "0" * 31 + "%0A"]


def upload(contents=CSV, name="my file.csv"):
    return client.post("/datasets", files={"file": (name, contents, "text/csv")})


def saved_id(contents=CSV):
    response = upload(contents)
    assert response.status_code == 201
    return response.json()["dataset"]["dataset_id"]


def listed():
    return client.get("/datasets").json()["datasets"]


def files():
    folder = dataset_store.DATASET_DIR
    return sorted(path.name for path in folder.iterdir()) if folder.exists() else []


def block_writes(table, action="INSERT"):
    """Make the database itself refuse a write."""
    with write_session() as session:
        session.execute(text(
            f"CREATE TRIGGER refuse BEFORE {action} ON {table} "
            "BEGIN SELECT RAISE(ABORT, 'refused'); END"
        ))


def test_upload_keeps_the_exact_bytes_under_a_generated_name():
    dataset = upload(name="../../my file.csv").json()["dataset"]

    assert files() == [f"{dataset['dataset_id']}.csv"]
    assert (dataset_store.DATASET_DIR / files()[0]).read_bytes() == CSV
    assert dataset["filename"] == "../../my file.csv"
    assert (dataset["row_count"], dataset["column_count"]) == (2, 2)
    assert dataset["file_size_bytes"] == len(CSV)
    assert dataset["created_at"].endswith(("Z", "+00:00"))


def test_list_shows_the_newest_first():
    first, second = saved_id(), saved_id()

    assert [item["dataset_id"] for item in listed()] == [second, first]


def test_view_has_the_same_summary_as_the_preview():
    preview = client.post(
        "/datasets/preview", files={"file": ("my file.csv", CSV, "text/csv")}
    ).json()["dataset"]

    dataset = client.get(f"/datasets/{saved_id()}").json()["dataset"]

    assert {name: dataset[name] for name in preview} == preview


def test_delete_removes_the_file_and_the_list_entry():
    dataset_id, kept = saved_id(), saved_id()

    assert client.delete(f"/datasets/{dataset_id}").status_code == 200

    assert files() == [f"{kept}.csv"]
    assert [item["dataset_id"] for item in listed()] == [kept]
    assert client.get(f"/datasets/{dataset_id}").status_code == 404
    assert client.delete(f"/datasets/{dataset_id}").status_code == 404


@pytest.mark.parametrize("dataset_id", UNKNOWN_IDS)
def test_unknown_or_unsafe_ids_are_not_found(dataset_id):
    (dataset_store.DATASET_DIR).mkdir()
    (dataset_store.DATASET_DIR / "abc.csv").write_bytes(CSV)

    assert client.get(f"/datasets/{dataset_id}").status_code == 404
    assert client.delete(f"/datasets/{dataset_id}").status_code in (404, 405)
    for path in ("plan", "train-baseline", "compare-models", "save-model"):
        response = client.post(f"/datasets/{dataset_id}/{path}", data={"target_column": "x"})
        assert response.status_code == 404
    assert files() == ["abc.csv"]


@pytest.mark.parametrize("name, contents, status", [
    ("d.txt", CSV, 400),
    ("d.csv", b"", 400),
    ("d.csv", b"a,b\n", 400),
    ("d.csv", b"a,b\n\xff\xfe,1\n", 400),
    ("d.csv", b"a,b\n" + b"1,2\n" * 50_000 + b"1,2,3,4\n", 400),
    ("d.csv", b"a,b\n" + b"1,2\n" * 3_000_000, 413),
])
def test_invalid_file_leaves_no_file_and_no_row(name, contents, status):
    assert upload(contents, name).status_code == status

    assert files() == [] and listed() == []


def test_refused_insert_leaves_no_file():
    block_writes("datasets")

    response = upload()

    assert response.status_code == 500
    assert "refused" not in response.text and "my file" not in response.text
    assert files() == [] and listed() == []


def test_failed_commit_leaves_no_file():
    def fail(connection):
        raise database.OperationalError("COMMIT", {}, Exception("disk full"))

    event.listen(database.get_engine(), "commit", fail)
    assert upload().status_code == 500
    event.remove(database.get_engine(), "commit", fail)

    assert files() == [] and listed() == []


def test_failed_file_write_leaves_no_row(monkeypatch):
    def fail(source, target):
        raise OSError("disk full")

    monkeypatch.setattr(predictor.os, "replace", fail)

    assert upload().status_code == 500
    assert files() == [] and listed() == []


def test_failed_delete_changes_nothing(monkeypatch):
    dataset_id = saved_id()

    def fail(self, missing_ok=False):
        raise PermissionError("not allowed")

    with monkeypatch.context() as patch:
        patch.setattr(type(dataset_store.DATASET_DIR), "unlink", fail)
        assert client.delete(f"/datasets/{dataset_id}").status_code == 500
    assert client.get(f"/datasets/{dataset_id}").status_code == 200

    block_writes("datasets", "UPDATE")
    assert client.delete(f"/datasets/{dataset_id}").status_code == 500
    assert client.get(f"/datasets/{dataset_id}").status_code == 200


def test_missing_file_is_explained_and_can_still_be_deleted():
    dataset_id = saved_id()
    (dataset_store.DATASET_DIR / f"{dataset_id}.csv").unlink()

    response = client.get(f"/datasets/{dataset_id}")
    assert response.status_code == 404 and "missing" in response.json()["detail"]
    assert listed()[0]["file_missing"] is True

    assert client.delete(f"/datasets/{dataset_id}").status_code == 200
    assert listed() == []


def test_requests_that_write_at_the_same_time_all_succeed():
    barrier, statuses = threading.Barrier(8), []

    def save():
        barrier.wait()
        statuses.append(upload().status_code)

    threads = [threading.Thread(target=save) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert statuses == [201] * 8
    assert len(listed()) == len(files()) == 8


def test_only_one_of_two_deletes_at_the_same_time_succeeds():
    dataset_id, barrier, statuses = saved_id(), threading.Barrier(2), []

    def delete():
        barrier.wait()
        statuses.append(client.delete(f"/datasets/{dataset_id}").status_code)

    threads = [threading.Thread(target=delete) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(statuses) == [200, 404]


def test_data_is_still_there_after_a_restart():
    with TestClient(app) as before:
        dataset_id = before.post(
            "/datasets", files={"file": ("d.csv", CSV, "text/csv")}
        ).json()["dataset"]["dataset_id"]
    database.close_engine()

    with TestClient(app) as after:
        assert [d["dataset_id"] for d in after.get("/datasets").json()["datasets"]] == [dataset_id]
        assert after.get(f"/datasets/{dataset_id}").json()["dataset"]["total_rows"] == 2


def special_files():
    """Return files whose meaning depends on how csv_service reads them."""
    df = make_data(120)
    df["plan"] = np.where(np.arange(120) % 3 == 0, "None", "basic")
    df["code"] = [f"00{n % 4}" for n in range(120)]
    df["joined"] = [f"{n % 28 + 1:02}/{n % 12 + 1:02}/2026" for n in range(120)]
    comma_numbers = df.assign(price=[f"{n},{n % 90 + 10}" for n in range(120)])
    return {
        "comma": df.to_csv(index=False),
        "tab": df.to_csv(index=False, sep="\t"),
        "semicolon with comma numbers": comma_numbers.to_csv(index=False, sep=";"),
        "bom": "\ufeff" + df.to_csv(index=False),
    }


@pytest.mark.parametrize("kind", special_files())
def test_saved_dataset_trains_exactly_like_an_upload(kind):
    contents = special_files()[kind].encode()
    dataset_id = saved_id(contents)
    fields = {"target_column": "churn", "exclude_columns": ["age"], "include_columns": ["customer_id"]}

    def both(path):
        uploaded = client.post(
            f"/datasets/{path}", files={"file": ("my file.csv", contents, "text/csv")}, data=fields
        )
        by_id = client.post(f"/datasets/{dataset_id}/{path}", data=fields)
        assert uploaded.status_code == by_id.status_code == 200
        return uploaded.json(), by_id.json()

    for path, key in (("plan", "plan"), ("train-baseline", "training"), ("compare-models", "comparison")):
        uploaded, by_id = both(path)
        assert uploaded[key] == by_id[key]
        assert uploaded["filename"] == by_id["filename"]

    models = [answer["saved_model"] for answer in both("save-model")]
    ids = [model.pop("model_id") for model in models]
    assert models[0] == models[1]
    predictions = [
        client.post(
            "/datasets/predict",
            files={"file": ("new.csv", contents, "text/csv")},
            data={"model_id": model_id},
        ).json()
        for model_id in ids
    ]
    assert predictions[0]["result"]["predictions"] == predictions[1]["result"]["predictions"]


def test_plan_errors_are_the_same_for_a_saved_dataset():
    contents = b"customer_id,y\n" + b"".join(b"%d,%d\n" % (n, n % 2) for n in range(60))

    response = client.post(f"/datasets/{saved_id(contents)}/plan", data={"target_column": "y"})

    assert response.status_code == 400
    assert response.json()["columns"][0]["can_change"] is True

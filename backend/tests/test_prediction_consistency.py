"""A row must get the same prediction whatever else is in the file."""

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import services.predictor as predictor
from main import app
from services.csv_service import _parse_csv

client = TestClient(app)

HEADER = "code,zone,plan,active,spend"
ROWS = [
    "1,007,None,True,700",
    "2,012,Basic,False,2500",
    "A,B1,Pro,TRUE,1200",
    "1,B1,None,false,900.5",
    "2,007,Pro,true,1e3",
]
BLANK_ROW = ",,,,"


def training_csv(rows=240):
    """Every column decides part of the target, so a misread cell matters."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "customer_id": range(rows),
        "code": rng.choice(["1", "2", "A"], rows),
        "zone": rng.choice(["007", "012", "B1"], rows),
        "plan": rng.choice(["None", "Basic", "Pro"], rows),
        "active": rng.choice(["True", "False"], rows),
        "spend": rng.integers(500, 3000, rows),
    })
    points = (
        2 * (df["code"] == "1") + 2 * (df["zone"] == "007") + 2 * (df["plan"] == "None")
        + (df["active"] == "True") + (df["spend"] < 1500)
    )
    df["left"] = np.where(points >= 4, "yes", "no")
    df.loc[:4, "active"] = ""
    return df.to_csv(index=False)


def post(path, text, **data):
    return client.post(
        f"/datasets/{path}",
        files={"file": ("d.csv", text.encode(), "text/csv")},
        data=data,
    )


@pytest.fixture(scope="module", autouse=True)
def model_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(predictor, "MODEL_DIR", folder)
        yield folder


@pytest.fixture(scope="module")
def model_id(model_folder):
    response = post("save-model", training_csv(), target_column="left")
    return response.json()["saved_model"]["model_id"]


@pytest.fixture(scope="module")
def older_model_id(model_folder, model_id):
    """The same model as it would have been saved before schemas existed."""
    saved = joblib.load(model_folder / f"{model_id}.joblib")
    del saved["schema"]
    joblib.dump(saved, model_folder / f"{'0' * 32}.joblib")
    return "0" * 32


def predict(model_id, rows, header=HEADER):
    response = post("predict", "\n".join([header, *rows]) + "\n", model_id=model_id)
    assert response.status_code == 200, response.text
    return response.json()["result"]


def answers(model_id, rows):
    return [
        (item["prediction"], item["confidence"])
        for item in predict(model_id, rows)["predictions"]
    ]


@pytest.mark.parametrize("model", ["model_id", "older_model_id"])
def test_row_gets_the_same_answer_alone_in_a_batch_and_beside_blanks(model, request):
    saved_id = request.getfixturevalue(model)

    alone = [answers(saved_id, [row])[0] for row in ROWS]

    assert len(set(alone)) > 1
    assert answers(saved_id, ROWS) == alone
    assert answers(saved_id, [*ROWS, BLANK_ROW])[:-1] == alone
    for row, expected in zip(ROWS, alone):
        assert answers(saved_id, [BLANK_ROW, row])[1] == expected


@pytest.mark.parametrize("model", ["model_id", "older_model_id"])
@pytest.mark.parametrize("row", ROWS)
def test_known_values_are_recognized_beside_a_blank_row(model, row, request):
    warnings = predict(request.getfixturevalue(model), [row, BLANK_ROW])["warnings"]

    assert not any("never saw" in text for text in warnings)
    assert sum("1 blank value(s)" in text for text in warnings) == 5


@pytest.mark.parametrize("column, value, other", [
    ("code", "1", "2"),
    ("zone", "007", "012"),
    ("plan", "None", "Basic"),
])
def test_category_value_reaches_the_model_unchanged(model_id, monkeypatch, column, value, other):
    seen = []
    original = predictor.read_like_training

    def spy(series, name, schema):
        result = original(series, name, schema)
        if name == column:
            seen.extend(result.tolist())
        return result

    monkeypatch.setattr(predictor, "read_like_training", spy)
    base = dict(zip(HEADER.split(","), ROWS[1].split(",")))
    rows = [",".join({**base, column: text}.values()) for text in (value, other, "")]
    predict(model_id, rows)

    assert seen[:2] == [value, other]
    assert pd.isna(seen[2])


@pytest.fixture(scope="module")
def mixed_code_model_id(model_folder):
    """A model whose code column holds "1", "2" and "B", and decides the target."""
    codes = np.random.default_rng(0).choice(["1", "2", "B"], 240)
    df = pd.DataFrame({"code": codes, "left": np.where(codes == "1", "yes", "no")})
    response = post("save-model", df.to_csv(index=False), target_column="left")
    return response.json()["saved_model"]["model_id"]


def test_blank_cell_does_not_turn_code_1_into_an_unknown_code(mixed_code_model_id):
    """Pandas reads 1 as 1.0 when another cell is blank, so "1" became "1.0"."""
    header = "code,note"
    alone = predict(mixed_code_model_id, ["1,x"], header)
    beside_blank = predict(mixed_code_model_id, ["1,x", ",x"], header)

    assert alone["predictions"][0]["prediction"] == "yes"
    assert beside_blank["predictions"][0] == alone["predictions"][0]
    assert not any("never saw" in text for text in beside_blank["warnings"])


@pytest.mark.parametrize("rows", [["9,x"], ["9,x", ",x"]])
def test_unseen_code_is_still_warned_about(mixed_code_model_id, rows):
    warnings = predict(mixed_code_model_id, rows, "code,note")["warnings"]

    assert "code: contains values the model never saw." in warnings


def test_different_spelling_of_a_code_is_not_the_same_code(model_id):
    warnings = predict(model_id, ["1,7,Basic,True,700"])["warnings"]

    assert warnings == ["zone: contains values the model never saw."]


def test_missing_category_is_filled_with_the_most_common_value(model_id, model_folder):
    pipeline = joblib.load(model_folder / f"{model_id}.joblib")["pipeline"]
    filler = pipeline.named_steps["prepare"].named_transformers_["categorical"].named_steps["fill"]
    code, zone, plan, active = filler.statistics_

    blank = answers(model_id, [",,,,700"])
    assert blank == answers(model_id, [f"{code},{zone},{plan},{active},700"])


def test_none_is_blank_in_number_and_true_false_columns(model_id):
    result = predict(model_id, ["1,007,None,None,None"])

    assert result["warnings"] == [
        "active: 1 blank value(s) filled using the training data.",
        "spend: 1 blank value(s) filled using the training data.",
    ]


def test_schema_is_saved_with_the_model(model_id, model_folder):
    schema = joblib.load(model_folder / f"{model_id}.joblib")["schema"]

    assert schema == {
        "features": ["code", "zone", "plan", "active", "spend"],
        "dtypes": {
            "code": "str", "zone": "str", "plan": "str", "active": "object", "spend": "int64",
        },
        "numeric": ["spend"],
        "categorical": ["code", "zone", "plan", "active"],
        "true_false": ["active"],
        "keeps_none": ["code", "zone", "plan"],
        "unused_columns": ["left", "customer_id"],
    }


def test_older_model_that_never_saw_none_treats_it_as_blank(older_model_id, model_folder):
    saved = joblib.load(model_folder / f"{older_model_id}.joblib")
    saved["known_categories"]["plan"].discard("None")
    joblib.dump(saved, model_folder / f"{'1' * 32}.joblib")

    for rows in (["1,007,None,True,700"], ["1,007,None,True,700", ROWS[1]]):
        warnings = predict("1" * 32, rows)["warnings"]
        assert warnings == ["plan: 1 blank value(s) filled using the training data."]


def test_new_columns_are_reported_but_unused_training_columns_are_not(model_id, older_model_id):
    header = f"{HEADER},customer_id,left,coupon"
    rows = [f"{ROWS[0]},5,yes,X"]

    assert predict(model_id, rows, header)["warnings"] == [
        "Ignored columns that were not in the training data: coupon."
    ]
    assert predict(older_model_id, rows, header)["warnings"] == []


def test_missing_columns_and_bad_numbers_are_still_refused(model_id):
    missing = post("predict", "code,zone\n1,007\n", model_id=model_id)
    bad = post("predict", f"{HEADER}\n1,007,None,True,lots\n", model_id=model_id)

    assert missing.status_code == bad.status_code == 400
    assert "plan, active, spend" in missing.json()["detail"]
    assert "spend must contain only numbers" in bad.json()["detail"]


def test_true_and_false_still_work_in_a_number_column(model_id):
    rows = ["1,007,None,True,true", "1,007,None,True,1"]

    assert len(set(answers(model_id, rows))) == 1


def test_original_cells_are_kept_in_the_download(model_id):
    lines = predict(model_id, [ROWS[0], BLANK_ROW])["predictions_csv"].splitlines()

    assert lines[1].startswith(f"{ROWS[0]},")


def test_dataframe_with_whole_floats_matches_text_codes(model_id):
    df = pd.DataFrame({
        "code": [1.0, np.nan], "zone": ["007", "012"], "plan": ["Pro", "Pro"],
        "active": [True, False], "spend": [700, 800],
    })
    original = df.copy()

    result = predictor.predict_rows(model_id, df)

    assert not any("never saw" in text for text in result["warnings"])
    pd.testing.assert_frame_equal(df, original)


def test_large_training_file_keeps_one_spelling_per_code():
    contents = b"c,x\n" + b"007,1\n" * 600_000 + b"A1,1\n"

    assert set(_parse_csv(contents)["c"]) == {"007", "A1"}

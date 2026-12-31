"""Long codes keep every digit, and measurements stay numbers."""

import joblib
import numpy as np
import pandas as pd
import pytest
from pandas.api.types import is_numeric_dtype

import services.predictor as predictor
from services.csv_service import SEARCH_BLOCK, _has_long_digits, _parse_csv
from services.input_schema import build_input_schema, read_like_training
from services.model_trainer import prepare_training_data

LONG = "0071234567890123456789012"


def parse(values, as_text=False):
    text = "value,other\n" + "".join(f"{value},1\n" for value in values)
    return _parse_csv(text.encode(), as_text)["value"]


@pytest.mark.parametrize("values", [
    [LONG, "0088888888888888888888888"],
    ["7123456789012345678901234", "8888888888888888888888888"],
    ["123456789012345678", "123456789012345679"],
    ["1234567890123456", "9999999999999999"],
    ["0000000000000000007", "0000000000000000008"],
    ["18446744073709551615", "18446744073709551614"],
    [LONG, "7", "0012"],
    ["0012345678901234567", "42"],
    [LONG, "-5"],
], ids=[
    "25 digits with zeros", "25 digits", "18 digits", "16 digits", "long but small value",
    "20 digits", "mixed lengths, too long for 64 bits", "mixed lengths, 19 digits", "with a sign",
])
def test_long_codes_keep_their_text(values):
    assert parse(values).tolist() == values

    with_blanks = parse([*values, "", "None"])
    assert with_blanks.tolist()[:-2] == values
    assert with_blanks.isna().tolist()[-2:] == [True, True]


@pytest.mark.parametrize("values", [
    ["1200", "35000", "42"],
    ["0.12345678901234567890", "12.5"],
    ["12345678901234567.25", "98765432109876543.5"],
    ["1e20", "2.5e18"],
    ["-1234567890123456789", "1234567890123456789"],
    ["1500", "20", "12345678901234567"],
    ["007", "012"],
    ["123456789012345", "999999999999999"],
], ids=[
    "ordinary", "long decimals", "large decimals", "scientific", "negative",
    "one large value", "short codes", "15 digits",
])
def test_measurements_stay_numbers(values):
    column = parse(values)

    assert is_numeric_dtype(column)
    assert column.astype(float).tolist() == [float(value) for value in values]


def make_csv(rows=300):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "account": rng.choice([LONG, "71234567890123456789012", "0099999999999999999999999"], rows),
        "card": rng.choice(["123456789012345678", "123456789012345679", ""], rows),
        "mixed": rng.choice(["0012345678901234567", "12345678901234567", "42"], rows),
        "amount": rng.normal(1000, 300, rows).round(6),
        "big_amount": rng.choice(["1500", "20", "12345678901234567", "None"], rows),
    })
    points = (
        2 * (df["account"] == LONG) + 2 * (df["card"] == "123456789012345679")
        + 2 * (df["mixed"] == "42") + (df["amount"] < 1000)
    )
    df["y"] = np.where(points >= 3, "yes", "no")
    return df


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(predictor, "MODEL_DIR", folder)
        df = _parse_csv(make_csv().to_csv(index=False).encode())
        yield folder, predictor.save_best_model(df, "y")["model_id"]


def predict(model_id, rows):
    df = _parse_csv(rows.to_csv(index=False).encode(), as_text=True)
    result = predictor.predict_rows(model_id, df)
    return [(p["prediction"], p["confidence"]) for p in result["predictions"]], result["warnings"]


def test_training_and_prediction_read_every_cell_the_same_way():
    contents = make_csv().to_csv(index=False).encode()
    prepared = prepare_training_data(_parse_csv(contents), "y")
    schema = build_input_schema(prepared, "y")
    text = _parse_csv(contents, as_text=True)

    assert schema["categorical"] == ["account", "card", "mixed"]
    assert schema["numeric"] == ["amount", "big_amount"]
    assert schema["keeps_none"] == []
    for name in schema["features"]:
        column = read_like_training(text[name], name, schema)
        if name in schema["numeric"]:
            column = pd.to_numeric(column).astype(float)
        pd.testing.assert_series_equal(column, prepared["features"][name], check_exact=True)


def test_codes_that_differ_only_in_zeros_or_the_last_digit_stay_apart(saved):
    _, model_id = saved
    row = {"account": LONG, "card": "123456789012345679", "mixed": "42", "amount": 900, "big_amount": 20}
    rows = pd.DataFrame([
        row,
        {**row, "account": LONG.lstrip("0")},
        {**row, "card": "123456789012345678"},
    ])

    batch, warnings = predict(model_id, rows)

    assert warnings == []
    assert len(set(batch)) == 3
    assert [predict(model_id, rows.iloc[[i]])[0][0] for i in range(3)] == batch


def test_older_model_still_recognizes_codes_it_stored_without_zeros(saved):
    folder, model_id = saved
    contents = joblib.load(folder / f"{model_id}.joblib")
    del contents["schema"]
    contents["known_categories"]["account"] = {LONG.lstrip("0"), "99999999999999999999999"}
    joblib.dump(contents, folder / f"{'0' * 32}.joblib")
    rows = make_csv(20).assign(card="123456789012345678", mixed="42")

    _, warnings = predict("0" * 32, rows)

    assert not any(text.startswith("account:") for text in warnings)


def test_large_file_with_mixed_lengths_reads_every_code_the_same_way():
    codes = ["42", "0012345678901234567", LONG]
    contents = (
        "code,amount\n" + "42,1.5\n" * 300_000 + "0012345678901234567,2.5\n" * 100_000
        + f"{LONG},3.5\n" * 50_000
    ).encode()

    for as_text in (False, True):
        df = _parse_csv(contents, as_text)
        assert df["code"].value_counts().to_dict() == dict(zip(codes, [300_000, 100_000, 50_000]))
    assert _parse_csv(contents)["amount"].dtype == "float64"


def test_long_digits_are_found_across_search_blocks():
    for shift in range(-2, 18):
        before = b"x" * (SEARCH_BLOCK - shift)
        assert _has_long_digits(before + b"1" * 16 + b"x")
        assert not _has_long_digits(before + b"1" * 15 + b"x")

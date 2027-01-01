"""A cleaned CSV changes only what was approved. Every other cell keeps its text."""

import pytest
from fastapi.testclient import TestClient

from main import app

CSV = "code,qty,active,plan\n007,1,TRUE,None\n007,1,TRUE,None\n012,,FALSE,Pro\n7,3.50,,Pro\n"


def post(path, text, **data):
    response = TestClient(app).post(
        f"/datasets/{path}", files={"file": ("d.csv", text.encode(), "text/csv")}, data=data,
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_removing_duplicates_keeps_the_text_of_every_other_row():
    result = post("remove-duplicates", CSV, approved="true")

    assert result["removed_count"] == 1
    assert result["cleaned_csv"] == (
        "code,qty,active,plan\n007,1,TRUE,None\n012,,FALSE,Pro\n7,3.50,,Pro\n"
    )


def test_different_codes_are_not_duplicates():
    text = "code,name\n007,Ann\n7,Ann\n"

    assert post("find-duplicates", text)["duplicate_count"] == 0
    result = post("remove-duplicates", text, approved="true")
    assert (result["removed_count"], result["cleaned_csv"]) == (0, text)


def test_cleaning_fills_only_the_blank_cells_of_approved_columns():
    result = post("apply-cleaning", CSV, target_column="plan", approved_columns="qty")

    assert result["changes"] == [{"column_name": "qty", "strategy": "median", "cells_filled": 1}]
    assert result["cleaned_csv"] == (
        "code,qty,active,plan\n007,1,TRUE,None\n007,1,TRUE,None\n012,1.0,FALSE,Pro\n7,3.50,,Pro\n"
    )


@pytest.mark.parametrize("extra", ["", ","])
def test_long_numbers_and_trailing_commas_survive(extra):
    text = f"id,when\n12345678901234567,1{extra}\n12345678901234568,{extra}\n"

    result = post("remove-duplicates", text, approved="true")

    assert result["cleaned_csv"] == "id,when\n12345678901234567,1\n12345678901234568,\n"

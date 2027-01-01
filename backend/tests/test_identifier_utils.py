from fractions import Fraction

import pytest

from services.identifier_utils import (
    has_identifier_name_hint,
    is_consecutive_integers,
    is_postal_code_name,
    is_unnamed_column,
)


@pytest.mark.parametrize("name", [
    "customer_id", "customerId", "customerid", "CUSTOMERID", "userid",
    "api_token", "customer_key", "serial_number",
    "account_number", "accountNo", "invoice_num", "phone", "home_phone", "phoneNumber",
    "mobile_number", "mobile", "fax", "primary_key",
])
def test_identifier_names(name):
    assert has_identifier_name_hint(name)


@pytest.mark.parametrize("name", [
    "token_count", "avg_token_length", "paid", "valid", "humid", "covid", "age",
    "has_id", "isValidId", "key_account", "has_phone", "phone_service", "phone_count",
    "number_of_orders", "account_age", "room_number", "row_number", "rownum",
    "minutes_phone", "cost_mobile",
])
def test_ordinary_names(name):
    assert not has_identifier_name_hint(name)


@pytest.mark.parametrize("name, expected", [
    ("zip", True), ("zip_code", True), ("customerZipCode", True), ("postcode", True),
    ("postal_code", True), ("PINCODE", True), ("pin_code", True),
    ("zip_median_income", False), ("zip_count", False), ("code", False), ("unzip", False),
])
def test_postal_code_names(name, expected):
    assert is_postal_code_name(name) is expected


def test_only_generated_names_count_as_unnamed():
    assert is_unnamed_column("Unnamed: 0")
    assert is_unnamed_column("Unnamed: 0.1")
    assert not is_unnamed_column("Unnamed product")


def test_number_too_large_for_a_float_does_not_crash():
    assert not is_consecutive_integers([Fraction(10**400, 3)] * 3)

from fractions import Fraction

import pytest

from services.identifier_utils import (
    has_identifier_name_hint,
    is_consecutive_integers,
    is_unnamed_column,
)


@pytest.mark.parametrize("name", [
    "customer_id", "customerId", "customerid", "CUSTOMERID", "userid",
    "api_token", "customer_key", "serial_number",
])
def test_identifier_names(name):
    assert has_identifier_name_hint(name)


@pytest.mark.parametrize("name", [
    "token_count", "avg_token_length", "paid", "valid", "humid", "covid", "age",
])
def test_ordinary_names(name):
    assert not has_identifier_name_hint(name)


def test_only_generated_names_count_as_unnamed():
    assert is_unnamed_column("Unnamed: 0")
    assert is_unnamed_column("Unnamed: 0.1")
    assert not is_unnamed_column("Unnamed product")


def test_number_too_large_for_a_float_does_not_crash():
    assert not is_consecutive_integers([Fraction(10**400, 3)] * 3)

import json
from datetime import datetime

import pandas as pd
import pytest

from services import column_profiler
from services.column_profiler import profile_columns


def _identifier(column_profile):
    return column_profile["identifier"]


def test_unique_customer_id_is_likely_identifier():
    df = pd.DataFrame({"customer_id": [101, 102, 103, 104]})

    result = profile_columns(df)

    assert _identifier(result[0])["status"] == "likely"
    assert _identifier(result[0])["needs_human_review"] is True


def test_repeated_customer_id_is_possible_identifier():
    df = pd.DataFrame({"customer_id": [101, 101, 101, 102]})

    result = profile_columns(df)

    assert result[0]["uniqueness_ratio"] == 0.5
    assert _identifier(result[0])["status"] == "possible"
    assert _identifier(result[0])["needs_human_review"] is True


def test_ab_code_pattern_is_possible_identifier():
    df = pd.DataFrame({"reference_code": ["AB101", "AB102", "AB103"]})

    result = profile_columns(df)

    assert _identifier(result[0])["status"] == "possible"
    assert any("code pattern" in reason for reason in _identifier(result[0])["reasons"])


def test_hyphenated_code_pattern_is_possible_identifier():
    df = pd.DataFrame({"code": ["TX-001", "TX-002", "TX-003"]})

    result = profile_columns(df)

    assert _identifier(result[0])["status"] == "possible"


def test_underscore_separated_code_pattern_is_possible_identifier():
    df = pd.DataFrame({"code": ["CUS_001", "CUS_002", "CUS_003"]})

    result = profile_columns(df)

    assert _identifier(result[0])["status"] == "possible"


def test_sequential_row_numbers_need_human_review():
    df = pd.DataFrame({"row_number": [1, 2, 3, 4]})

    result = profile_columns(df)

    identifier = _identifier(result[0])
    assert identifier["status"] == "possible"
    assert identifier["needs_human_review"] is True
    assert any("years" in reason for reason in identifier["reasons"])


def test_year_values_are_possible_sequential_identifier_and_require_review():
    result = profile_columns(pd.DataFrame({"year": [2020, 2021, 2022]}))

    identifier = _identifier(result[0])
    assert identifier["status"] == "possible"
    assert identifier["needs_human_review"] is True


def test_shuffled_consecutive_integers_are_detected_and_require_review():
    result = profile_columns(pd.DataFrame({"measure": [2022, 2020, 2021]}))

    identifier = _identifier(result[0])
    assert identifier["status"] == "possible"
    assert identifier["needs_human_review"] is True


def test_large_consecutive_integers_are_detected_without_precision_loss():
    start = 10**30
    result = profile_columns(
        pd.DataFrame({"sequence": [start + 2, start, start + 1]})
    )

    identifier = _identifier(result[0])
    assert identifier["status"] == "possible"
    assert identifier["needs_human_review"] is True


def test_unique_age_is_not_automatically_an_identifier():
    df = pd.DataFrame({"age": [21, 33, 45, 59]})

    result = profile_columns(df)

    assert _identifier(result[0])["status"] == "not_enough_evidence"


def test_repeated_city_is_not_an_identifier():
    df = pd.DataFrame({"city": ["Oslo", "Lima", "Oslo", "Lima"]})

    result = profile_columns(df)

    assert _identifier(result[0])["status"] == "not_enough_evidence"


def test_boolean_flag_is_not_an_identifier():
    df = pd.DataFrame({"flag": [True, False, True, False]})

    result = profile_columns(df)

    assert _identifier(result[0])["status"] == "not_enough_evidence"


def test_all_null_identifier_named_column_has_insufficient_evidence():
    df = pd.DataFrame({"customer_id": [None, None, None]})

    result = profile_columns(df)

    assert _identifier(result[0])["status"] == "not_enough_evidence"
    assert result[0]["non_null_count"] == 0


def test_uuid_values_are_likely_identifier_evidence():
    df = pd.DataFrame({
        "reference": [
            "550e8400-e29b-41d4-a716-446655440000",
            "550e8400-e29b-41d4-a716-446655440001",
            "550e8400-e29b-41d4-a716-446655440002",
        ]
    })

    result = profile_columns(df)

    assert _identifier(result[0])["status"] == "likely"
    assert any("UUID" in reason for reason in _identifier(result[0])["reasons"])


def test_missing_values_are_excluded_from_uniqueness_and_counts():
    df = pd.DataFrame({"record_id": [1001, None, 1002, None]})

    result = profile_columns(df)

    assert result[0]["non_null_count"] == 2
    assert result[0]["missing_count"] == 2
    assert result[0]["missing_percentage"] == 50.0
    assert result[0]["unique_count"] == 2
    assert result[0]["uniqueness_ratio"] == 1.0
    assert _identifier(result[0])["status"] == "likely"


def test_datetime_values_are_json_serializable_and_dataframe_is_unchanged():
    df = pd.DataFrame({
        "created_at": [
            datetime(2025, 1, 1),
            datetime(2025, 1, 2),
            datetime(2025, 1, 3),
        ]
    })
    original = df.copy(deep=True)

    result = profile_columns(df, include_samples=True)

    json.dumps(result)
    pd.testing.assert_frame_equal(df, original)
    assert result[0]["sample_values"] == [
        "2025-01-01T00:00:00",
        "2025-01-02T00:00:00",
        "2025-01-03T00:00:00",
    ]


def test_empty_dataframe_returns_no_profiles():
    assert profile_columns(pd.DataFrame()) == []


def test_one_non_null_identifier_value_is_not_pattern_evidence():
    result = profile_columns(pd.DataFrame({"customer_id": [123]}))

    assert _identifier(result[0])["status"] == "possible"
    assert any(
        "Only one non-null value" in reason
        for reason in _identifier(result[0])["reasons"]
    )


def test_duplicate_column_names_are_profiled_positionally():
    df = pd.DataFrame(
        [[101, 101], [102, 101], [103, 101]],
        columns=["customer_id", "customer_id"],
    )

    result = profile_columns(df)

    assert [profile["column_name"] for profile in result] == [
        "customer_id",
        "customer_id",
    ]
    assert result[0]["unique_count"] == 3
    assert result[1]["unique_count"] == 1
    assert _identifier(result[0])["status"] == "likely"
    assert _identifier(result[1])["status"] == "possible"


def test_samples_are_disabled_by_default():
    result = profile_columns(pd.DataFrame({"city": ["Oslo", "Lima"]}))

    assert result[0]["sample_values"] == []


def test_samples_can_be_enabled_and_are_limited_to_three_values():
    result = profile_columns(
        pd.DataFrame({"city": ["Oslo", "Lima", "Tokyo", "Accra"]}),
        include_samples=True,
    )

    assert result[0]["sample_values"] == ["Oslo", "Lima", "Tokyo"]


def test_mixed_type_values_do_not_crash_pattern_detection():
    result = profile_columns(
        pd.DataFrame({"reference_code": ["AB101", 102, "AB103"]})
    )

    assert result[0]["identifier"]["status"] == "not_enough_evidence"


def test_values_that_cannot_be_hashed_do_not_crash():
    df = pd.DataFrame({"tags": [["a"], ["b"], ["a"]]})

    assert profile_columns(df)[0]["unique_count"] == 2


@pytest.mark.parametrize("values, expected", [
    (["AB101", "AB102", "AB103"], True),
    (["AB101", "AB101", "AB102"], True),
    (["x-1", "x-2", "x-2"], True),
    (["AB101", "CD102", "AB103"], False),
    (["AB101", "AB-102", "AB103"], False),
    (["AB101", "hello", "AB103"], False),
    (["AB101", 102, "AB103"], False),
    (["AB101", "AB102"], False),
])
def test_code_format_is_recognized_even_when_codes_repeat(values, expected):
    assert column_profiler.matches_code_format(values) is expected


def test_repeated_codes_keep_their_profiler_status():
    codes = [f"AB{number}" for number in range(101, 121)]
    codes[1] = codes[0]

    identifier = _identifier(profile_columns(pd.DataFrame({"reference": codes}))[0])

    assert identifier["status"] == "not_enough_evidence"
    assert not any("code pattern" in reason for reason in identifier["reasons"])


@pytest.mark.parametrize("name, values", [
    ("customer_id", [1, 2, 3]), ("customer_id", [1, 1, 2]), ("reference", ["AB1", "AB2", "AB3"]),
    ("measure", [5, None, 6, 7]), ("city", ["Oslo", "Oslo", None]), ("empty", [None, None]),
])
def test_one_column_assessment_matches_the_profile(name, values):
    df = pd.DataFrame({name: values})

    assert column_profiler.assess_identifier(name, df[name]) == _identifier(profile_columns(df)[0])


def test_profile_fields_are_unchanged():
    profile = profile_columns(pd.DataFrame({"customer_id": [1, 2, 3]}))[0]

    assert set(profile) == {
        "column_name", "data_type", "non_null_count", "missing_count", "missing_percentage",
        "unique_count", "uniqueness_ratio", "sample_values", "identifier",
    }
    assert set(profile["identifier"]) == {"status", "reasons", "needs_human_review"}

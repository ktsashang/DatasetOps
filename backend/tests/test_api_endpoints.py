import csv
from io import StringIO

from fastapi.testclient import TestClient

from main import app
from services.csv_service import MAX_UPLOAD_SIZE

client = TestClient(app)


def test_preview_valid_csv():
    response = client.post(
        "/datasets/preview",
        files={
            "file": (
                "customers.csv",
                b"customer_id,age,monthly_spend,churn\n101,25,1200,0\n",
                "text/csv"
            )
        }
    )

    assert response.status_code == 200
    assert response.json()["dataset"]["total_rows"] == 1


def test_validate_valid_csv():
    response = client.post(
        "/datasets/validate",
        files={
            "file": (
                "customers.csv",
                b"customer_id,age,monthly_spend,churn\n101,25,1200,0\n",
                "text/csv"
            )
        },
        data={"target_column": "churn"}
    )

    assert response.status_code == 200
    validation = response.json()["validation"]
    assert validation["is_valid"] is True
    assert validation["target_column"] == "churn"
    assert validation["feature_columns"] == [
        "customer_id",
        "age",
        "monthly_spend"
    ]
    assert validation["errors"] == []


def test_validate_nonexistent_target_column():
    response = client.post(
        "/datasets/validate",
        files={
            "file": (
                "customers.csv",
                b"customer_id,age,monthly_spend,churn\n101,25,1200,0\n",
                "text/csv"
            )
        },
        data={"target_column": "does_not_exist"}
    )

    assert response.status_code == 200
    validation = response.json()["validation"]
    assert validation["is_valid"] is False
    assert validation["target_column"] == "does_not_exist"
    assert validation["feature_columns"] == []
    assert validation["errors"] == [
        "Target column 'does_not_exist' does not exist."
    ]


def test_validate_missing_target_column_returns_422():
    response = client.post(
        "/datasets/validate",
        files={
            "file": (
                "customers.csv",
                b"customer_id,age,monthly_spend,churn\n101,25,1200,0\n",
                "text/csv"
            )
        }
    )

    assert response.status_code == 422


def test_analyze_target_returns_target_assessment():
    response = client.post(
        "/datasets/analyze-target",
        files={
            "file": (
                "training.csv",
                b"label,feature\n0,first\n1,second\n0,third\n",
                "text/csv",
            )
        },
        data={"target_column": "label"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["message"] == "Target analysis completed."
    assert body["filename"] == "training.csv"
    assert body["target_analysis"] == {
        "task_type": "classification",
        "total_rows": 3,
        "missing_target_count": 0,
        "unique_count": 2,
        "smallest_class_percentage": 33.33,
        "warnings": ["Target has fewer than 50 labelled rows."],
    }


def test_analyze_target_unknown_column_returns_400():
    response = client.post(
        "/datasets/analyze-target",
        files={
            "file": (
                "training.csv",
                b"label,feature\n0,first\n1,second\n",
                "text/csv",
            )
        },
        data={"target_column": "unknown"},
    )

    assert response.status_code == 400


def test_unsupported_file_returns_400():
    response = client.post(
        "/datasets/preview",
        files={"file": ("customers.txt", b"hello", "text/plain")}
    )

    assert response.status_code == 400


def test_empty_file_returns_400():
    response = client.post(
        "/datasets/preview",
        files={"file": ("empty.csv", b"", "text/csv")}
    )

    assert response.status_code == 400


def test_invalid_encoding_returns_400():
    response = client.post(
        "/datasets/preview",
        files={"file": ("invalid.csv", b"\xff\xfe\xfa", "text/csv")}
    )

    assert response.status_code == 400


def test_oversized_file_returns_413():
    response = client.post(
        "/datasets/preview",
        files={
            "file": (
                "large.csv",
                b"a" * (MAX_UPLOAD_SIZE + 1),
                "text/csv"
            )
        }
    )


def test_find_duplicates_reports_duplicate_row_numbers():
    response = client.post(
        "/datasets/find-duplicates",
        files={
            "file": (
                "customers.csv",
                b"city,population\nOslo,1\nLima,2\nOslo,1\n",
                "text/csv",
            )
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "message": "Duplicate rows identified.",
        "filename": "customers.csv",
        "total_rows": 3,
        "duplicate_count": 1,
        "duplicate_row_numbers": [3],
    }


def test_remove_duplicates_requires_approval():
    response = client.post(
        "/datasets/remove-duplicates",
        files={
            "file": (
                "customers.csv",
                b"city,population\nOslo,1\nOslo,1\n",
                "text/csv",
            )
        },
        data={"approved": "false"},
    )

    assert response.status_code == 400


def test_remove_duplicates_returns_cleaned_csv_after_approval():
    response = client.post(
        "/datasets/remove-duplicates",
        files={
            "file": (
                "customers.csv",
                b"city,population\nOslo,1\nOslo,1\nLima,2\n",
                "text/csv",
            )
        },
        data={"approved": "true"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "message": "Approved duplicate rows removed successfully.",
        "filename": "customers.csv",
        "removed_count": 1,
        "cleaned_csv": "city,population\nOslo,1\nLima,2\n",
    }


def test_analyze_quality_valid_csv():
    response = client.post(
        "/datasets/analyze-quality",
        files={
            "file": (
                "customers.csv",
                b"age,city\n20,Oslo\n30,Lima\n",
                "text/csv"
            )
        }
    )

    assert response.status_code == 200
    body = response.json()
    assert body["message"] == "Dataset quality analysis completed."
    assert body["filename"] == "customers.csv"

    quality_analysis = body["quality_analysis"]
    assert set(quality_analysis) == {
        "total_rows",
        "total_columns",
        "total_missing_values",
        "missing_values_by_column",
        "duplicate_rows",
        "numerical_columns",
        "categorical_columns",
        "constant_columns",
        "identifier_columns",
    }
    assert quality_analysis["total_rows"] == 2
    assert quality_analysis["total_columns"] == 2
    assert quality_analysis["numerical_columns"] == ["age"]
    assert quality_analysis["categorical_columns"] == ["city"]
    assert quality_analysis["identifier_columns"] == []


def test_analyze_quality_returns_basic_and_advanced_sections():
    response = client.post(
        "/datasets/analyze-quality",
        files={
            "file": (
                "customers.csv",
                b"age,city\n20,Chennai\n30,chennai\n40, CHENNAI \n",
                "text/csv"
            )
        }
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "message",
        "filename",
        "quality_analysis",
        "advanced_quality_analysis",
    }
    assert set(body["quality_analysis"]) == {
        "total_rows",
        "total_columns",
        "total_missing_values",
        "missing_values_by_column",
        "duplicate_rows",
        "numerical_columns",
        "categorical_columns",
        "constant_columns",
        "identifier_columns",
    }
    assert set(body["advanced_quality_analysis"]) == {
    "all_null_columns",
    "near_constant_columns",
    "high_cardinality_columns",
    "inconsistent_categories",
    "numeric_outliers",
    }
    assert body["advanced_quality_analysis"]["inconsistent_categories"] == [
        {
            "column_name": "city",
            "column_index": 1,
            "normalized_value": None,
            "variants": [],
            "variant_count": 3,
            "affected_rows": 3,
        }
    ]


def test_analyze_quality_can_return_category_examples():
    response = client.post(
        "/datasets/analyze-quality",
        params={"include_examples": "true"},
        files={
            "file": (
                "customers.csv",
                b"city\nChennai\nchennai\n CHENNAI \n",
                "text/csv"
            )
        }
    )

    assert response.status_code == 200
    assert response.json()["advanced_quality_analysis"][
        "inconsistent_categories"
    ] == [
        {
            "column_name": "city",
            "column_index": 0,
            "normalized_value": "chennai",
            "variants": ["Chennai", "chennai", " CHENNAI "],
            "variant_count": 3,
            "affected_rows": 3,
        }
    ]


def test_analyze_quality_unsupported_file_returns_400():
    response = client.post(
        "/datasets/analyze-quality",
        files={"file": ("customers.txt", b"hello", "text/plain")}
    )

    assert response.status_code == 400


def test_analyze_quality_empty_file_returns_400():
    response = client.post(
        "/datasets/analyze-quality",
        files={"file": ("empty.csv", b"", "text/csv")}
    )

    assert response.status_code == 400


def test_analyze_quality_oversized_file_returns_413():
    response = client.post(
        "/datasets/analyze-quality",
        files={
            "file": (
                "large.csv",
                b"a" * (MAX_UPLOAD_SIZE + 1),
                "text/csv"
            )
        }
    )

    assert response.status_code == 413


def test_analyze_quality_invalid_encoding_returns_400():
    response = client.post(
        "/datasets/analyze-quality",
        files={"file": ("invalid.csv", b"\xff\xfe\xfa", "text/csv")}
    )

    assert response.status_code == 400


def test_profile_columns_successful_csv_upload():
    response = client.post(
        "/datasets/profile-columns",
        files={
            "file": (
                "customers.csv",
                b"customer_id,city\n101,Oslo\n102,Lima\n",
                "text/csv"
            )
        }
    )

    assert response.status_code == 200
    body = response.json()
    assert body["message"] == "Dataset columns profiled successfully."
    assert body["filename"] == "customers.csv"
    assert [column["column_name"] for column in body["columns"]] == [
        "customer_id",
        "city",
    ]
    assert body["columns"][0]["identifier"]["status"] == "likely"


def test_profile_columns_omits_sample_values_by_default():
    response = client.post(
        "/datasets/profile-columns",
        files={
            "file": ("cities.csv", b"city\nOslo\nLima\n", "text/csv")
        }
    )

    assert response.status_code == 200
    assert all(column["sample_values"] == [] for column in response.json()["columns"])


def test_profile_columns_can_include_sample_values():
    response = client.post(
        "/datasets/profile-columns",
        params={"include_samples": "true"},
        files={
            "file": (
                "cities.csv",
                b"city\nOslo\nLima\nTokyo\nAccra\n",
                "text/csv"
            )
        }
    )

    assert response.status_code == 200
    assert response.json()["columns"][0]["sample_values"] == [
        "Oslo",
        "Lima",
        "Tokyo",
    ]


def test_profile_columns_unsupported_file_returns_400():
    response = client.post(
        "/datasets/profile-columns",
        files={"file": ("cities.txt", b"hello", "text/plain")}
    )

    assert response.status_code == 400


def test_profile_columns_oversized_file_returns_413():
    response = client.post(
        "/datasets/profile-columns",
        files={
            "file": (
                "large.csv",
                b"a" * (MAX_UPLOAD_SIZE + 1),
                "text/csv"
            )
        }
    )

    assert response.status_code == 413


def test_recommend_cleaning_successful_csv_upload():
    response = client.post(
        "/datasets/recommend-cleaning",
        files={
            "file": (
                "customers.csv",
                b"age,city\n20,Oslo\nNA,Oslo\n40,Lima\n",
                "text/csv"
            )
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["message"] == "Missing-value treatment recommendations generated."
    assert body["filename"] == "customers.csv"
    assert body["cleaning_recommendations"]["recommendations"][0][
        "recommended_strategy"
    ] == "median"


def test_recommend_cleaning_target_with_missing_values_requires_review():
    response = client.post(
        "/datasets/recommend-cleaning",
        files={
            "file": (
                "training.csv",
                b"label,feature\nyes,1\nNA,2\nno,3\n",
                "text/csv"
            )
        },
        data={"target_column": "label"},
    )

    assert response.status_code == 200
    recommendation = response.json()["cleaning_recommendations"][
        "recommendations"
    ][0]
    assert recommendation["column_role"] == "target"
    assert recommendation["recommended_strategy"] == "review_missing_target"
    assert recommendation["recommended_action"] == "review"


def test_recommend_cleaning_unknown_target_returns_400():
    response = client.post(
        "/datasets/recommend-cleaning",
        files={
            "file": (
                "training.csv",
                b"feature\n1\n2\n",
                "text/csv"
            )
        },
        data={"target_column": "label"},
    )

    assert response.status_code == 400


def test_recommend_cleaning_unsupported_file_returns_400():
    response = client.post(
        "/datasets/recommend-cleaning",
        files={"file": ("customers.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 400


def test_recommend_cleaning_oversized_file_returns_413():
    response = client.post(
        "/datasets/recommend-cleaning",
        files={
            "file": (
                "large.csv",
                b"a" * (MAX_UPLOAD_SIZE + 1),
                "text/csv"
            )
        },
    )

    assert response.status_code == 413


def test_apply_cleaning_approves_two_columns():
    response = client.post(
        "/datasets/apply-cleaning",
        files={
            "file": (
                "customers.csv",
                b"age,city,label\n10,Oslo,0\nNA,Oslo,1\n30,NA,0\n",
                "text/csv"
            )
        },
        data={
            "target_column": "label",
            "approved_columns": ["age", "city"],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["message"] == "Approved cleaning operations applied successfully."
    assert body["filename"] == "customers.csv"
    assert body["changes"] == [
        {"column_name": "age", "strategy": "median", "cells_filled": 1},
        {"column_name": "city", "strategy": "mode", "cells_filled": 1},
    ]
    cleaned_rows = list(csv.reader(StringIO(body["cleaned_csv"])))
    assert cleaned_rows[2] == ["20.0", "Oslo", "1"]
    assert cleaned_rows[3] == ["30.0", "Oslo", "0"]


def test_apply_cleaning_leaves_unapproved_column_blank():
    response = client.post(
        "/datasets/apply-cleaning",
        files={
            "file": (
                "customers.csv",
                b"age,city,label\n10,Oslo,0\nNA,NA,1\n30,Lima,0\n",
                "text/csv"
            )
        },
        data={
            "target_column": "label",
            "approved_columns": ["age"],
        },
    )

    assert response.status_code == 200
    cleaned_rows = list(csv.reader(StringIO(response.json()["cleaned_csv"])))
    assert cleaned_rows[2] == ["20.0", "", "1"]


def test_apply_cleaning_cannot_approve_target_column():
    response = client.post(
        "/datasets/apply-cleaning",
        files={
            "file": (
                "training.csv",
                b"score,label\n10,0\nNA,1\n20,0\n",
                "text/csv"
            )
        },
        data={
            "target_column": "label",
            "approved_columns": ["label"],
        },
    )

    assert response.status_code == 400


def test_apply_cleaning_unknown_column_returns_400():
    response = client.post(
        "/datasets/apply-cleaning",
        files={
            "file": (
                "training.csv",
                b"score,label\n10,0\nNA,1\n20,0\n",
                "text/csv"
            )
        },
        data={
            "target_column": "label",
            "approved_columns": ["unknown"],
        },
    )

    assert response.status_code == 400


def test_apply_cleaning_requires_approved_columns():
    response = client.post(
        "/datasets/apply-cleaning",
        files={
            "file": (
                "training.csv",
                b"score,label\n10,0\nNA,1\n20,0\n",
                "text/csv"
            )
        },
        data={"target_column": "label"},
    )

    assert response.status_code == 422


def test_apply_cleaning_unsupported_file_returns_400():
    response = client.post(
        "/datasets/apply-cleaning",
        files={"file": ("training.txt", b"hello", "text/plain")},
        data={
            "target_column": "label",
            "approved_columns": ["score"],
        },
    )

    assert response.status_code == 400


def test_apply_cleaning_oversized_file_returns_413():
    response = client.post(
        "/datasets/apply-cleaning",
        files={
            "file": (
                "large.csv",
                b"a" * (MAX_UPLOAD_SIZE + 1),
                "text/csv"
            )
        },
        data={
            "target_column": "label",
            "approved_columns": ["score"],
        },
    )

    assert response.status_code == 413


def test_apply_cleaning_accepts_comma_separated_columns():
    response = client.post(
        "/datasets/apply-cleaning",
        files={"file": ("c.csv", b"age,city,label\n10,Oslo,0\nNA,Oslo,1\n30,NA,0\n", "text/csv")},
        data={"target_column": "label", "approved_columns": "age,city"},
    )

    assert response.status_code == 200
    assert len(response.json()["changes"]) == 2
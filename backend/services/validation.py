def check_required_columns(df):
    required_columns = {
        "customer_id",
        "age",
        "monthly_spend",
        "churn"
    }

    actual_columns = set(df.columns)

    missing_columns = required_columns - actual_columns

    return {
        "is_valid": len(missing_columns) == 0,
        "missing_columns": sorted(missing_columns)
    }
def validate_dataset(df, target_column):
    errors = []

    if df.empty:
        errors.append("Dataset contains no rows.")

    if target_column not in df.columns:
        errors.append(
            f"Target column '{target_column}' does not exist."
        )
        feature_columns = []
    else:
        feature_columns = [
            column for column in df.columns
            if column != target_column
        ]

    if target_column in df.columns and not feature_columns:
        errors.append("Dataset must contain at least one feature column.")

    return {
        "is_valid": len(errors) == 0,
        "target_column": target_column,
        "feature_columns": feature_columns,
        "errors": errors
    }
import pandas as pd

from services.validation import check_required_columns


# Test 1: Invalid dataset
invalid_df = pd.DataFrame({
    "customer_id": [101, 102],
    "age": [25, 32],
    "monthly_spend": [1200, 1800]
})

# Test 2: Valid dataset
valid_df = pd.DataFrame({
    "customer_id": [101, 102],
    "age": [25, 32],
    "monthly_spend": [1200, 1800],
    "churn": [0, 1]
})


invalid_result = check_required_columns(invalid_df)
valid_result = check_required_columns(valid_df)

print("Invalid dataset result:")
print(invalid_result)

print("\nValid dataset result:")
print(valid_result)
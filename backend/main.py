from pathlib import Path
from fastapi.responses import FileResponse, JSONResponse

from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from services.csv_service import (
    CSVFileTooLargeError,
    CSVServiceError,
    read_csv_upload,
)
from services.column_profiler import profile_columns
from services.dataset_summary import summarize_dataset
from services.advanced_quality_analyzer import analyze_advanced_quality
from services.cleaning_executor import apply_approved_cleaning, fill_original_text
from services.cleaning_recommender import recommend_missing_value_treatment
from services.quality_analyzer import analyze_dataset_quality
from services.validation import validate_dataset
from services.duplicate_handler import (
    find_duplicate_rows,
    remove_duplicate_rows,
)
from services.target_analyzer import analyze_target
from services.model_trainer import NoUsableColumnsError, train_baseline_model
from services.model_comparer import compare_models
from services.training_planner import describe_columns, plan_training
from services.predictor import (
    ModelNotFoundError,
    predict_rows,
    save_best_model,
)

# Lets the caller correct the automatic choice; leave it out to detect it.
TaskType = Literal["classification", "regression"]
# One form field per column name, so a name may contain commas.
ColumnNames = Annotated[list[str] | None, Form()]

app = FastAPI(
    title="DatasetOps API",
    description="Agentic AI Development Workspace",
    version="0.2.0"
)

@app.get("/")
def home():
    return {
        "message": "Welcome to DatasetOps!",
        "status": "running",
        "version": "0.2.0"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


def csv_http_error(error: CSVServiceError) -> HTTPException:
    """Convert a CSV service failure into an HTTP response."""
    if isinstance(error, CSVFileTooLargeError):
        status_code = 413
    else:
        status_code = 400

    return HTTPException(status_code=status_code, detail=str(error))


@app.post("/datasets/preview", tags=["Datasets"])
async def preview_dataset(file: UploadFile = File(...)):
    try:
        parsed_upload = await read_csv_upload(file)
    except CSVServiceError as error:
        raise csv_http_error(error) from error

    summary = await run_in_threadpool(summarize_dataset, parsed_upload.dataframe)

    return {
        "message": "Dataset uploaded and profiled successfully.",
        "dataset": {
            "filename": parsed_upload.filename,
            "file_size_bytes": parsed_upload.file_size_bytes,
            **summary,
        },
    }


@app.post("/datasets/validate", tags=["Datasets"])
async def validate_uploaded_dataset(
    file: UploadFile = File(...),
    target_column: str = Form(...)
):
    try:
        parsed_upload = await read_csv_upload(file)
    except CSVServiceError as error:
        raise csv_http_error(error) from error

    df = parsed_upload.dataframe

    result = validate_dataset(df, target_column)

    return {
        "message": "Dataset validation completed.",
        "validation": result
    }


@app.post("/datasets/find-duplicates", tags=["Datasets"])
async def find_uploaded_dataset_duplicates(file: UploadFile = File(...)):
    try:
        # Compare the text, because 007 and 7 are different codes.
        parsed_upload = await read_csv_upload(file, as_text=True)
    except CSVServiceError as error:
        raise csv_http_error(error) from error

    return {
        "message": "Duplicate rows identified.",
        "filename": parsed_upload.filename,
        **await run_in_threadpool(find_duplicate_rows, parsed_upload.dataframe),
    }


@app.post("/datasets/remove-duplicates", tags=["Datasets"])
async def remove_uploaded_dataset_duplicates(
    file: UploadFile = File(...),
    approved: bool = Form(...),
):
    try:
        # Compare the text, because 007 and 7 are different codes.
        parsed_upload = await read_csv_upload(file, as_text=True)
    except CSVServiceError as error:
        raise csv_http_error(error) from error

    try:
        cleaned_df, removed_count = await run_in_threadpool(
            remove_duplicate_rows,
            parsed_upload.dataframe,
            approved=approved,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {
        "message": "Approved duplicate rows removed successfully.",
        "filename": parsed_upload.filename,
        "removed_count": removed_count,
        "cleaned_csv": await run_in_threadpool(cleaned_df.to_csv, index=False),
    }


@app.post("/datasets/analyze-quality", tags=["Datasets"])
async def analyze_uploaded_dataset_quality(
    file: UploadFile = File(...),
    include_examples: bool = Query(default=False),
):
    try:
        parsed_upload = await read_csv_upload(file)
    except CSVServiceError as error:
        raise csv_http_error(error) from error

    quality_analysis = await run_in_threadpool(
        analyze_dataset_quality,
        parsed_upload.dataframe,
    )
    advanced_quality_analysis = await run_in_threadpool(
        analyze_advanced_quality,
        parsed_upload.dataframe,
        include_examples=include_examples,
    )

    return {
        "message": "Dataset quality analysis completed.",
        "filename": parsed_upload.filename,
        "quality_analysis": quality_analysis,
        "advanced_quality_analysis": advanced_quality_analysis,
    }


@app.post("/datasets/profile-columns", tags=["Datasets"])
async def profile_uploaded_dataset_columns(
    file: UploadFile = File(...),
    include_samples: bool = False,
):
    try:
        parsed_upload = await read_csv_upload(file)
    except CSVServiceError as error:
        raise csv_http_error(error) from error

    return {
        "message": "Dataset columns profiled successfully.",
        "filename": parsed_upload.filename,
        "columns": await run_in_threadpool(
            profile_columns,
            parsed_upload.dataframe,
            include_samples=include_samples,
        ),
    }


@app.post("/datasets/recommend-cleaning", tags=["Datasets"])
async def recommend_uploaded_dataset_cleaning(
    file: UploadFile = File(...),
    target_column: str | None = Form(default=None),
):
    try:
        parsed_upload = await read_csv_upload(file)
    except CSVServiceError as error:
        raise csv_http_error(error) from error

    requested_target = (
        target_column
        if target_column is not None and target_column.strip()
        else None
    )
    try:
        cleaning_recommendations = await run_in_threadpool(
            recommend_missing_value_treatment,
            parsed_upload.dataframe,
            target_column=requested_target,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {
        "message": "Missing-value treatment recommendations generated.",
        "filename": parsed_upload.filename,
        "cleaning_recommendations": cleaning_recommendations,
    }
@app.post("/datasets/apply-cleaning", tags=["Datasets"])
async def apply_uploaded_dataset_cleaning(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    approved_columns: list[str] = Form(...),
):
    try:
        parsed_upload = await read_csv_upload(file, keep_original=True)
    except CSVServiceError as error:
        raise csv_http_error(error) from error

    # The /docs page can send several items as one comma-separated value
    columns = parsed_upload.dataframe.columns
    if len(approved_columns) == 1 and approved_columns[0] not in columns:
        approved_columns = [
            name.strip() for name in approved_columns[0].split(",")
        ]

    try:
        cleaned_df, changes = await run_in_threadpool(
            apply_approved_cleaning,
            parsed_upload.dataframe,
            approved_columns=approved_columns,
            target_column=target_column,
        )
        cleaned_text = await run_in_threadpool(
            fill_original_text, parsed_upload.original, parsed_upload.dataframe, cleaned_df
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {
        "message": "Approved cleaning operations applied successfully.",
        "filename": parsed_upload.filename,
        "changes": changes,
        "cleaned_csv": await run_in_threadpool(cleaned_text.to_csv, index=False),
    }


@app.post("/datasets/analyze-target", tags=["Datasets"])
async def analyze_uploaded_dataset_target(
    file: UploadFile = File(...),
    target_column: str = Form(...),
):
    try:
        parsed_upload = await read_csv_upload(file)
    except CSVServiceError as error:
        raise csv_http_error(error) from error

    try:
        target_analysis = await run_in_threadpool(
            analyze_target,
            parsed_upload.dataframe,
            target_column,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {
        "message": "Target analysis completed.",
        "filename": parsed_upload.filename,
        "target_analysis": target_analysis,
    }


@app.post("/datasets/plan", tags=["Datasets"])
async def plan_uploaded_dataset_training(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    task_type: TaskType | None = Form(default=None),
    include_columns: ColumnNames = None,
    exclude_columns: ColumnNames = None,
):
    try:
        parsed_upload = await read_csv_upload(file)
    except CSVServiceError as error:
        raise csv_http_error(error) from error

    try:
        plan = await run_in_threadpool(
            plan_training,
            parsed_upload.dataframe,
            target_column,
            task_type,
            include_columns,
            exclude_columns,
        )
    except NoUsableColumnsError as error:
        # The user may still include a column, so the page needs the full list.
        columns = await run_in_threadpool(
            describe_columns, parsed_upload.dataframe, error.decisions
        )
        return JSONResponse({"detail": str(error), "columns": columns}, status_code=400)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {
        "message": "Training plan created.",
        "filename": parsed_upload.filename,
        "plan": plan,
    }


@app.post("/datasets/train-baseline", tags=["Datasets"])
async def train_uploaded_dataset_baseline(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    task_type: TaskType | None = Form(default=None),
    include_columns: ColumnNames = None,
    exclude_columns: ColumnNames = None,
):
    try:
        parsed_upload = await read_csv_upload(file)
    except CSVServiceError as error:
        raise csv_http_error(error) from error

    try:
        training = await run_in_threadpool(
            train_baseline_model,
            parsed_upload.dataframe,
            target_column,
            task_type,
            include_columns,
            exclude_columns,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {
        "message": "Baseline model trained.",
        "filename": parsed_upload.filename,
        "training": training,
    }


@app.post("/datasets/compare-models", tags=["Datasets"])
async def compare_uploaded_dataset_models(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    task_type: TaskType | None = Form(default=None),
    include_columns: ColumnNames = None,
    exclude_columns: ColumnNames = None,
):
    try:
        parsed_upload = await read_csv_upload(file)
    except CSVServiceError as error:
        raise csv_http_error(error) from error

    try:
        comparison = await run_in_threadpool(
            compare_models,
            parsed_upload.dataframe,
            target_column,
            task_type,
            include_columns,
            exclude_columns,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {
        "message": "Models compared.",
        "filename": parsed_upload.filename,
        "comparison": comparison,
    }


@app.post("/datasets/save-model", tags=["Models"])
async def save_uploaded_dataset_model(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    task_type: TaskType | None = Form(default=None),
    include_columns: ColumnNames = None,
    exclude_columns: ColumnNames = None,
):
    try:
        parsed_upload = await read_csv_upload(file)
    except CSVServiceError as error:
        raise csv_http_error(error) from error

    try:
        saved_model = await run_in_threadpool(
            save_best_model,
            parsed_upload.dataframe,
            target_column,
            task_type,
            include_columns,
            exclude_columns,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {"message": "Model saved.", "saved_model": saved_model}


@app.post("/datasets/predict", tags=["Models"])
async def predict_uploaded_dataset(
    file: UploadFile = File(...),
    model_id: str = Form(...),
):
    try:
        # The model's saved schema decides the types, not this file.
        parsed_upload = await read_csv_upload(file, as_text=True)
    except CSVServiceError as error:
        raise csv_http_error(error) from error

    try:
        result = await run_in_threadpool(
            predict_rows,
            model_id.strip(),
            parsed_upload.dataframe,
        )
    except ModelNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    # A large file gives many predictions, so the JSON is built in a thread too.
    return await run_in_threadpool(
        JSONResponse,
        {"message": "Predictions created.", "result": result},
    )


@app.get("/app", include_in_schema=False)
def web_page():
    return FileResponse(Path(__file__).parent / "static" / "index.html")

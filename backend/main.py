import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from fastapi.responses import FileResponse, JSONResponse

from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from agent_routes import router as agent_router
from services import database, predictor, training_worker
from services.agent_llm import LLMChangedError
from services.agent_sessions import TooManySessionsError
from services.agent_store import SessionConflictError, SessionNotFoundError
from services.agent_worker import AgentWorker
from services.csv_service import (
    CSVFileTooLargeError,
    CSVServiceError,
    ParsedCSVUpload,
    read_csv_upload,
    receive_csv_upload,
)
from services.dataset_store import (
    DatasetNotFoundError,
    delete_dataset,
    list_datasets,
    read_dataset,
    save_dataset,
    view_dataset,
)
from services.errors import describe_error
from services.model_store import delete_model, list_models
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
from services.model_trainer import (
    NoUsableColumnsError,
    prepare_training_data,
    train_baseline_model,
)
from services.model_comparer import compare_models
from services.run_store import (
    QueueFullError,
    RunNotFoundError,
    UnexpectedTrainingError,
    list_runs,
    queue_run,
    train_and_record,
    view_run,
)
from services.storage_lock import hold_storage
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

logger = logging.getLogger(__name__)
# How long a stop waits for the agent, after the training worker has stopped.
AGENT_STOP_SECONDS = 0.5


def create_workers(app: FastAPI) -> None:
    """Connect the two workers: each one wakes the other after a change."""
    app.state.agent_worker = AgentWorker(on_queued=lambda: app.state.worker.wake())
    app.state.worker = training_worker.TrainingWorker(on_change=app.state.agent_worker.wake)


@asynccontextmanager
async def prepare_storage(app: FastAPI) -> AsyncIterator[None]:
    """Prepare the database and start the workers. An error stops the app.

    The lock comes first, because the server only notices that its port is taken after
    this. A second copy must not repair what the first one is still working on.
    """
    lock = await run_in_threadpool(hold_storage, predictor.MODEL_DIR.parent)
    worker_ended = True
    try:
        await run_in_threadpool(database.run_migrations)
        await run_in_threadpool(training_worker.clean_up)
        create_workers(app)
        app.state.worker.start()
        app.state.agent_worker.start()
        try:
            yield
        finally:
            app.state.agent_worker.request_stop()
            worker_ended = await run_in_threadpool(app.state.worker.stop)
            agent_ended = await run_in_threadpool(app.state.agent_worker.join, AGENT_STOP_SECONDS)
            worker_ended = worker_ended and agent_ended
            await run_in_threadpool(database.close_engine)
    finally:
        # A thread that is still training keeps the lock until the process ends.
        if worker_ended:
            lock.release()


app = FastAPI(
    title="DatasetOps API",
    description="Agentic AI Development Workspace",
    version="0.2.0",
    lifespan=prepare_storage,
)
# Replaced by new workers at every start.
create_workers(app)
app.include_router(agent_router)


@app.middleware("http")
async def hide_unexpected_errors(request: Request, call_next: Callable) -> Response:
    """Log where an unexpected error happened, but not its message.

    The web server would otherwise print the message, which can quote cell values.
    """
    try:
        return await call_next(request)
    except Exception as error:
        logger.error("Request failed: %s", describe_error(error))
        return JSONResponse({"detail": "The server had an unexpected error."}, status_code=500)


@app.exception_handler(DatasetNotFoundError)
@app.exception_handler(RunNotFoundError)
@app.exception_handler(ModelNotFoundError)
@app.exception_handler(SessionNotFoundError)
def not_found(_: Request, error: Exception) -> JSONResponse:
    """Answer requests for something that does not exist or was deleted."""
    return JSONResponse({"detail": str(error)}, status_code=404)


@app.exception_handler(QueueFullError)
@app.exception_handler(TooManySessionsError)
def queue_full(_: Request, error: Exception) -> JSONResponse:
    """Answer when too many runs or sessions are already waiting."""
    return JSONResponse({"detail": str(error)}, status_code=429)


@app.exception_handler(SessionConflictError)
@app.exception_handler(LLMChangedError)
def conflict(_: Request, error: Exception) -> JSONResponse:
    """Answer requests that come too late, or no longer fit what is true now."""
    return JSONResponse({"detail": str(error)}, status_code=409)


@app.exception_handler(database.SQLAlchemyError)
@app.exception_handler(OSError)
def storage_failed(_: Request, error: Exception) -> JSONResponse:
    """Answer when the database or disk fails. The log never gets the message,
    because it could contain user data."""
    logger.error("Storage failed: %s", describe_error(error))
    return JSONResponse(
        {"detail": "The server could not read or save its data. Please try again."},
        status_code=500,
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


@dataclass
class TrainingChoices:
    """The form fields that the plan and every training endpoint share."""

    target_column: Annotated[str, Form()]
    task_type: Annotated[TaskType | None, Form()] = None
    include_columns: ColumnNames = None
    exclude_columns: ColumnNames = None

    def as_arguments(self) -> tuple[Any, ...]:
        """Return the choices in the order that the services expect."""
        return self.target_column, self.task_type, self.include_columns, self.exclude_columns


Choices = Annotated[TrainingChoices, Depends()]


async def read_upload(
    file: UploadFile, as_text: bool = False, keep_original: bool = False
) -> ParsedCSVUpload:
    """Parse an uploaded file, or answer with the matching HTTP error."""
    try:
        return await read_csv_upload(file, as_text, keep_original)
    except CSVServiceError as error:
        raise csv_http_error(error) from error


async def find_duplicates(csv_file: ParsedCSVUpload) -> dict:
    """Count the duplicate rows of a file that was read as text."""
    return {
        "message": "Duplicate rows identified.",
        "filename": csv_file.filename,
        **await run_in_threadpool(find_duplicate_rows, csv_file.dataframe),
    }


async def remove_duplicates(csv_file: ParsedCSVUpload, approved: bool) -> dict:
    """Return a copy without duplicate rows. The file must have been read as text."""
    try:
        cleaned_df, removed_count = await run_in_threadpool(
            remove_duplicate_rows, csv_file.dataframe, approved=approved
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {
        "message": "Approved duplicate rows removed successfully.",
        "filename": csv_file.filename,
        "removed_count": removed_count,
        "cleaned_csv": await run_in_threadpool(cleaned_df.to_csv, index=False),
    }


async def recommend_cleaning(csv_file: ParsedCSVUpload, target_column: str | None) -> dict:
    """Suggest how the blanks of each column could be filled."""
    requested_target = target_column if target_column and target_column.strip() else None
    try:
        cleaning_recommendations = await run_in_threadpool(
            recommend_missing_value_treatment, csv_file.dataframe, target_column=requested_target
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {
        "message": "Missing-value treatment recommendations generated.",
        "filename": csv_file.filename,
        "cleaning_recommendations": cleaning_recommendations,
    }


async def apply_cleaning(
    csv_file: ParsedCSVUpload, target_column: str, approved_columns: list[str]
) -> dict:
    """Return a copy with filled blanks. The file must have been read with its original."""
    # The /docs page can send several items as one comma-separated value
    columns = csv_file.dataframe.columns
    if len(approved_columns) == 1 and approved_columns[0] not in columns:
        approved_columns = [name.strip() for name in approved_columns[0].split(",")]

    try:
        cleaned_df, changes = await run_in_threadpool(
            apply_approved_cleaning,
            csv_file.dataframe,
            approved_columns=approved_columns,
            target_column=target_column,
        )
        cleaned_text = await run_in_threadpool(
            fill_original_text, csv_file.original, csv_file.dataframe, cleaned_df
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {
        "message": "Approved cleaning operations applied successfully.",
        "filename": csv_file.filename,
        "changes": changes,
        "cleaned_csv": await run_in_threadpool(cleaned_text.to_csv, index=False),
    }


async def make_plan(csv_file: ParsedCSVUpload, choices: TrainingChoices) -> Any:
    """Plan the training of an uploaded or saved dataset."""
    try:
        plan = await run_in_threadpool(
            plan_training, csv_file.dataframe, *choices.as_arguments()
        )
    except NoUsableColumnsError as error:
        # The user may still include a column, so the page needs the full list.
        columns = await run_in_threadpool(
            describe_columns, csv_file.dataframe, error.decisions
        )
        return JSONResponse({"detail": str(error), "columns": columns}, status_code=400)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {
        "message": "Training plan created.",
        "filename": csv_file.filename,
        "plan": plan,
    }


async def run_training(
    train: Callable[..., dict],
    kind: str,
    csv_file: ParsedCSVUpload,
    choices: TrainingChoices,
    dataset_id: str | None = None,
) -> dict:
    """Train in a thread and record the run."""
    try:
        return await run_in_threadpool(
            train_and_record,
            train,
            csv_file.dataframe,
            *choices.as_arguments(),
            kind=kind,
            dataset_name=csv_file.filename,
            dataset_id=dataset_id,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except UnexpectedTrainingError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


async def train_baseline(
    csv_file: ParsedCSVUpload, choices: TrainingChoices, dataset_id: str | None = None
) -> dict:
    """Train the baseline on an uploaded or saved dataset."""
    training = await run_training(
        train_baseline_model, "baseline", csv_file, choices, dataset_id
    )
    return {
        "message": "Baseline model trained.",
        "filename": csv_file.filename,
        "training": training,
    }


async def compare(
    csv_file: ParsedCSVUpload, choices: TrainingChoices, dataset_id: str | None = None
) -> dict:
    """Compare models on an uploaded or saved dataset."""
    comparison = await run_training(
        compare_models, "compare", csv_file, choices, dataset_id
    )
    return {
        "message": "Models compared.",
        "filename": csv_file.filename,
        "comparison": comparison,
    }


async def save_model(
    csv_file: ParsedCSVUpload, choices: TrainingChoices, dataset_id: str | None = None
) -> dict:
    """Save the best model for an uploaded or saved dataset."""
    saved_model = await run_training(
        save_best_model, "save", csv_file, choices, dataset_id
    )
    return {"message": "Model saved.", "saved_model": saved_model}


@app.post("/datasets/find-duplicates", tags=["Datasets"])
async def find_uploaded_dataset_duplicates(file: UploadFile = File(...)):
    # Compare the text, because 007 and 7 are different codes.
    return await find_duplicates(await read_upload(file, as_text=True))


@app.post("/datasets/remove-duplicates", tags=["Datasets"])
async def remove_uploaded_dataset_duplicates(
    file: UploadFile = File(...),
    approved: bool = Form(...),
):
    return await remove_duplicates(await read_upload(file, as_text=True), approved)


@app.post("/datasets/recommend-cleaning", tags=["Datasets"])
async def recommend_uploaded_dataset_cleaning(
    file: UploadFile = File(...),
    target_column: str | None = Form(default=None),
):
    return await recommend_cleaning(await read_upload(file), target_column)


@app.post("/datasets/apply-cleaning", tags=["Datasets"])
async def apply_uploaded_dataset_cleaning(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    approved_columns: list[str] = Form(...),
):
    csv_file = await read_upload(file, keep_original=True)
    return await apply_cleaning(csv_file, target_column, approved_columns)


@app.post("/datasets/plan", tags=["Datasets"])
async def plan_uploaded_dataset_training(choices: Choices, file: UploadFile = File(...)):
    return await make_plan(await read_upload(file), choices)


@app.post("/datasets/train-baseline", tags=["Datasets"])
async def train_uploaded_dataset_baseline(choices: Choices, file: UploadFile = File(...)):
    return await train_baseline(await read_upload(file), choices)


@app.post("/datasets/compare-models", tags=["Datasets"])
async def compare_uploaded_dataset_models(choices: Choices, file: UploadFile = File(...)):
    return await compare(await read_upload(file), choices)


@app.post("/datasets/save-model", tags=["Models"])
async def save_uploaded_dataset_model(choices: Choices, file: UploadFile = File(...)):
    return await save_model(await read_upload(file), choices)


@app.post("/datasets", status_code=201, tags=["Saved datasets"])
async def upload_dataset(file: UploadFile = File(...)):
    try:
        filename, contents = await receive_csv_upload(file)
        dataset = await run_in_threadpool(save_dataset, contents, filename)
    except CSVServiceError as error:
        raise csv_http_error(error) from error

    return {"message": "Dataset saved.", "dataset": dataset}


@app.get("/datasets", tags=["Saved datasets"])
async def get_datasets():
    return {"datasets": await run_in_threadpool(list_datasets)}


@app.get("/datasets/{dataset_id}", tags=["Saved datasets"])
async def get_dataset(dataset_id: str):
    return {"dataset": await run_in_threadpool(view_dataset, dataset_id)}


@app.delete("/datasets/{dataset_id}", tags=["Saved datasets"])
async def remove_dataset(dataset_id: str):
    await run_in_threadpool(delete_dataset, dataset_id)
    return {"message": "Dataset deleted. Its run history is kept."}


# A saved dataset never changes. The cleaned copy is only part of the answer.
@app.post("/datasets/{dataset_id}/find-duplicates", tags=["Saved datasets"])
async def find_saved_dataset_duplicates(dataset_id: str):
    return await find_duplicates(await run_in_threadpool(read_dataset, dataset_id, as_text=True))


@app.post("/datasets/{dataset_id}/remove-duplicates", tags=["Saved datasets"])
async def remove_saved_dataset_duplicates(dataset_id: str, approved: bool = Form(...)):
    csv_file = await run_in_threadpool(read_dataset, dataset_id, as_text=True)
    return await remove_duplicates(csv_file, approved)


@app.post("/datasets/{dataset_id}/recommend-cleaning", tags=["Saved datasets"])
async def recommend_saved_dataset_cleaning(
    dataset_id: str, target_column: str | None = Form(default=None)
):
    return await recommend_cleaning(await run_in_threadpool(read_dataset, dataset_id), target_column)


@app.post("/datasets/{dataset_id}/apply-cleaning", tags=["Saved datasets"])
async def apply_saved_dataset_cleaning(
    dataset_id: str,
    target_column: str = Form(...),
    approved_columns: list[str] = Form(...),
):
    csv_file = await run_in_threadpool(read_dataset, dataset_id, keep_original=True)
    return await apply_cleaning(csv_file, target_column, approved_columns)


@app.post("/datasets/{dataset_id}/plan", tags=["Saved datasets"])
async def plan_saved_dataset_training(dataset_id: str, choices: Choices):
    return await make_plan(await run_in_threadpool(read_dataset, dataset_id), choices)


@app.post("/datasets/{dataset_id}/train-baseline", tags=["Saved datasets"])
async def train_saved_dataset_baseline(dataset_id: str, choices: Choices):
    csv_file = await run_in_threadpool(read_dataset, dataset_id)
    return await train_baseline(csv_file, choices, dataset_id)


@app.post("/datasets/{dataset_id}/compare-models", tags=["Saved datasets"])
async def compare_saved_dataset_models(dataset_id: str, choices: Choices):
    csv_file = await run_in_threadpool(read_dataset, dataset_id)
    return await compare(csv_file, choices, dataset_id)


@app.post("/datasets/{dataset_id}/save-model", tags=["Saved datasets"])
async def save_saved_dataset_model(dataset_id: str, choices: Choices):
    csv_file = await run_in_threadpool(read_dataset, dataset_id)
    return await save_model(csv_file, choices, dataset_id)


@app.post("/runs", status_code=202, tags=["Runs"])
async def add_run(request: Request, dataset_id: Annotated[str, Form()], choices: Choices):
    """Train in the background. Ask GET /runs/{run_id} how far it is."""
    csv_file = await run_in_threadpool(read_dataset, dataset_id)
    try:
        # The checks that training itself makes, so a refused choice creates no run.
        await run_in_threadpool(
            prepare_training_data, csv_file.dataframe, *choices.as_arguments()
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    run_id = await run_in_threadpool(
        queue_run, *choices.as_arguments(), dataset_id=dataset_id, dataset_name=csv_file.filename
    )
    request.app.state.worker.wake()
    return {"message": "Training was added to the queue.", "run_id": run_id, "status": "queued"}


@app.get("/runs", tags=["Runs"])
async def get_runs():
    return {"runs": await run_in_threadpool(list_runs)}


@app.get("/runs/{run_id}", tags=["Runs"])
async def get_run(run_id: str):
    return {"run": await run_in_threadpool(view_run, run_id)}


@app.get("/models", tags=["Models"])
async def get_models():
    return {"models": await run_in_threadpool(list_models)}


@app.delete("/models/{model_id}", tags=["Models"])
async def remove_model(model_id: str):
    await run_in_threadpool(delete_model, model_id)
    return {"message": "Model deleted. Its run history is kept."}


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

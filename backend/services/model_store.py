"""List and delete saved models. predictor.py writes and loads their files."""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import joinedload

from services import predictor
from services.database import SavedModel, read_session, utc_now, write_session
from services.predictor import ModelNotFoundError, model_path


def build_model_entry(result: dict[str, Any]) -> SavedModel:
    """Describe the file that save_best_model just wrote."""
    path, score_name = model_path(result["model_id"]), result["selection_score"]
    return SavedModel(
        id=result["model_id"],
        model_type=result["model"],
        score_name=score_name,
        score=result["test_metrics"][score_name],
        file_path=path.name,
        file_size_bytes=path.stat().st_size,
        created_at=utc_now(),
    )


def _describe(model: SavedModel) -> dict[str, Any]:
    return {
        "model_id": model.id,
        "run_id": model.run_id,
        "target_column": model.run.target_column,
        "task_type": model.run.task_type,
        "model_type": model.model_type,
        "score_name": model.score_name,
        "score": model.score,
        "file_size_bytes": model.file_size_bytes,
        "created_at": model.created_at.isoformat(),
        "details_known": True,
        "file_missing": not (predictor.MODEL_DIR / model.file_path).is_file(),
    }


def _describe_older_files(known_ids: set[str]) -> list[dict[str, Any]]:
    """Describe model files without a database entry, using only name, size and date.

    The files are not opened: loading a model runs code, so a list must never do it.
    """
    described = []
    for path in predictor.MODEL_DIR.glob("*.joblib"):
        generated = predictor.MODEL_ID_PATTERN.fullmatch(path.stem)
        if not generated or path.stem in known_ids or not path.is_file():
            continue
        details = path.stat()
        described.append({
            "model_id": path.stem,
            "run_id": None,
            "target_column": None,
            "task_type": None,
            "model_type": None,
            "score_name": None,
            "score": None,
            "file_size_bytes": details.st_size,
            "created_at": datetime.fromtimestamp(details.st_mtime, UTC).isoformat(),
            "details_known": False,
            "file_missing": False,
        })
    return described


def list_models() -> list[dict[str, Any]]:
    """Return all models, newest first, including files from older versions."""
    with read_session() as session:
        query = (
            select(SavedModel)
            .where(SavedModel.deleted_at.is_(None))
            .options(joinedload(SavedModel.run))
        )
        models = [_describe(model) for model in session.scalars(query)]
    models += _describe_older_files({model["model_id"] for model in models})
    return sorted(models, key=lambda model: model["created_at"], reverse=True)


def delete_model(model_id: str) -> None:
    """Remove the file and the list entry. The run stays in the history.

    The order of the steps is explained in dataset_store.delete_dataset.
    """
    path = model_path(model_id)
    with write_session() as session:
        model = session.get(SavedModel, model_id)
        listed = model is not None and model.deleted_at is None
        if not listed and not path.is_file():
            raise ModelNotFoundError()
        if listed:
            model.deleted_at = utc_now()
            session.flush()
        path.unlink(missing_ok=True)

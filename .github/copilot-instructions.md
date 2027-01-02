# DatasetOps – Copilot Development Instructions

## Project purpose

DatasetOps is an AI-powered dataset preparation and machine learning development workspace.

## Technology stack

In use:

- Backend: Python 3.12, FastAPI
- Data processing: Pandas, NumPy
- Machine learning: Scikit-learn
- Database: SQLite by default, PostgreSQL through DATABASE_URL, with SQLAlchemy and Alembic
- Agent orchestration: LangGraph, with an optional OpenAI-compatible LLM
- Frontend: one HTML page with plain JavaScript
- Tests: pytest, run by GitHub Actions

Planned, but not in the project yet:

- Frontend: React and TypeScript
- Experiment tracking: MLflow
- Deployment: Docker

## Engineering rules

1. Follow clean architecture and separation of concerns.
2. Keep API routes, business logic, data processing and ML logic separate.
3. Write modular, reusable and maintainable code.
4. Use type hints and meaningful docstrings.
5. Handle errors explicitly.
6. Never hardcode dataset-specific column names unless required by a particular example.
7. Never execute arbitrary AI-generated Python code from uploaded datasets.
8. Never expose API keys, passwords or secrets.
9. Add tests for new functionality.
10. Avoid unnecessary dependencies.

## Development workflow

1. Inspect existing code before making changes.
2. Explain the implementation plan before significant changes.
3. Make small, focused changes.
4. Explain every modified file and important design decision.
5. Run relevant tests after implementation.
6. Never claim a test passed unless it was actually executed.
7. Do not overwrite existing files without inspecting their contents.

## Learning requirement

The developer is learning software engineering and aiml engineering. Explain important concepts, libraries, functions and architectural decisions so the developer can understand and defend the implementation in interviews.

## Current backend structure

- backend/main.py: FastAPI application and thin endpoints. Slow work runs in a thread.
- backend/agent_routes.py: thin endpoints of the agent
- backend/services/: data and machine learning logic
  - Reading files: csv_service.py (upload checks, delimiter, blanks)
  - Types and names: data_type_utils.py, identifier_utils.py, date_features.py (date
    formats, and the DateParts step that saved models import by its path)
  - Describing data: dataset_summary.py, column_profiler.py, validation.py,
    quality_analyzer.py, advanced_quality_analyzer.py, target_analyzer.py
  - Cleaning: cleaning_recommender.py, cleaning_executor.py, duplicate_handler.py,
    duplicate_remover.py (cuts rows out of the original bytes)
  - Training: model_trainer.py (select_features decides which columns are used, and
    _build_pipeline holds every fitted step), model_comparer.py, training_planner.py
  - Saved data: database.py (tables, sessions, migrations), dataset_store.py,
    model_store.py, run_store.py (records every run and its status)
  - Background training: training_worker.py (one thread that trains queued runs),
    storage_lock.py (only one copy of the app per folder)
  - Agent: agent_sessions.py (what users can do), agent_graph.py (the LangGraph workflow),
    agent_worker.py (one thread that runs it), agent_store.py (tables and status changes),
    agent_tools.py (read-only tools), agent_actions.py (proposals and their rules),
    agent_llm.py (prompts and limits), agent_explainer.py (checks the LLM's text and fills in
    numbers), llm_client.py (the only code that talks to an LLM), checkpoints.py
  - Errors: errors.py (UserInputError has a message that is safe to store)
  - Prediction: input_schema.py (how training read each column), predictor.py (saves
    models and predicts)
- backend/migrations/, backend/alembic.ini: database migrations, applied at startup
- backend/models/, backend/datasets/, backend/datasetops.db: saved data, created by the
  app and ignored by Git
- backend/static/index.html: the web page. Names and texts are only added as plain text,
  never as HTML.
- backend/.env.example: the possible settings, without values. The real .env is ignored by Git.
- backend/tests/: the test suite. conftest.py gives every test temporary storage.
  server_app.py is the app for tests that start a real server process.
- backend/benchmarks/: slow measurements that are not part of the tests
- backend/sample_*.csv: small example files
- requirements.txt: pinned dependencies
- .github/workflows/tests.yml: runs the tests on GitHub

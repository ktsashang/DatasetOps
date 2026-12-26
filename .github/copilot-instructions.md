# DatasetOps – Copilot Development Instructions

## Project purpose

DatasetOps is an AI-powered dataset preparation and machine learning development workspace.

## Technology stack

- Backend: Python 3.12, FastAPI
- Data processing: Pandas, NumPy
- Machine Learning: Scikit-learn
- Agent orchestration: LangGraph
- Database: PostgreSQL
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

- backend/main.py: FastAPI application and endpoints
- backend/services/validation.py: dataset validation logic
- backend/test_validation.py: current validation tests

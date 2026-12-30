# DatasetOps

## Set up on macOS

From the repository root, create and activate a Python 3.12 virtual
environment in `backend/`:

```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the pinned dependencies from the repository root's `requirements.txt`:

```bash
python -m pip install -r ../requirements.txt
```

Run the test suite from `backend/`:

```bash
python -m pytest -q
```

Start the API from `backend/`:

```bash
python -m uvicorn main:app
```

Open the interactive API documentation at
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Identifier handling

A column needs identifier review if the quality analyzer flags it **or** its
name looks like an ID. The name check also catches repeated IDs, so identifiers
are never automatically filled.

## Command verification

The Python 3.12 environment, dependency installation, test, and API commands
were checked on macOS. Requirements were installed in a temporary environment
outside the project, and the API's `/docs` page returned HTTP 200. No listed
commands were left untested.

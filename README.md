# DatasetOps

[![Tests](https://github.com/ktsashang/DatasetOps/actions/workflows/tests.yml/badge.svg)](https://github.com/ktsashang/DatasetOps/actions/workflows/tests.yml)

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

GitHub also runs these tests on every pull request and every push to `main`.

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

Training leaves out columns that look like identifiers, and columns of row
numbers whose header is blank. Other columns of consecutive whole numbers are
used, but with a warning. The web page at
[http://127.0.0.1:8000/app](http://127.0.0.1:8000/app) lists every column left
out.

## Choosing the kind of answer

Training detects whether the target is a category or a number. To correct it,
send `task_type` as `classification` or `regression` to `train-baseline`,
`compare-models` or `save-model`, or use "Kind of answer" on the web page.

## Blank values

Empty cells and words such as `NA` and `null` are read as blank. The word
`None` is kept as a category in text columns, and read as blank in number,
true/false and date columns.


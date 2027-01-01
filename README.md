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
name looks like an ID, an account number or a phone number. The name check also
catches repeated IDs, so identifiers are never automatically filled. Names that
ask a question, such as `has_id`, are ordinary columns.

Training leaves out columns that look like identifiers, and columns of row
numbers whose header is blank. Other columns of consecutive whole numbers are
used, but with a warning. The web page at
[http://127.0.0.1:8000/app](http://127.0.0.1:8000/app) lists every column left
out.

Postal codes such as `zip_code` are used as categories, because they are labels
and not amounts.

## Messy numbers

If at least 90% of a text column with more than 20 different values are numbers,
training reads it as a number column. Amounts such as `$1,200` and `₹12,34,567`
become numbers. Anything unclear, such as `unknown` or `1,20`, is treated as
blank, and a warning says how many cells and where the first one is.

## Cleaned files

`remove-duplicates` and `apply-cleaning` keep the original text of every cell
they were not asked to change, so `007` stays `007`. Cells with words such as
`NA` are written as empty cells.

## When a model is not saved

`save-model` refuses a model that is not clearly better than simple guessing,
because a small lead can be luck. How clear it must be depends on the number of
rows, so weak but real models are still saved. A model that was no better than
guessing on the test rows is saved with a warning.

Exact copies of rows are used only once in training, because a copy in both the
training and the test rows makes scores look too good. A few equal rows, or
equal rows in data with few different values, are kept.

## Training plan

`POST /datasets/plan` explains what training will do, without training
anything: the kind of problem, the role and preparation of every column, which
models are the most promising, and warnings about the data. The web page shows
the plan once you select a target column. It never selects one for you.

The columns, steps and models come from the training code itself. The order of
the models follows simple rules: with fewer than 500 rows, or fewer than 10
rows per model input, the simplest model comes first. It is only a starting
guess, because training compares every model and keeps the best one.

## Training speed and model size

The random forest trains 100 trees, using every CPU core. Each tree learns from
at most 40,000 random rows and is at most 20 levels deep, which limits training
time and the size of the saved model. The random seed is fixed, so the same file
gives the same model.

To measure save time, file size and test score on generated data, run this from
`backend/`. It is slow, so it is not part of the tests:

```bash
python benchmarks/save_model.py
```

## Choosing the kind of answer

Training detects whether the target is a category or a number. To correct it,
send `task_type` as `classification` or `regression` to `plan`,
`train-baseline`, `compare-models` or `save-model`, or use "Kind of answer" on the web page.

## Blank values

Empty cells and words such as `NA` and `null` are read as blank. The word
`None` is kept as a category in text columns, and read as blank in number,
true/false and date columns.

## Consistent predictions

Each saved model remembers how training read every column. Prediction files are
read as text and converted the same way, so a row gets the same answer whatever
other rows are in the file, and codes such as `007` keep their zeros.

Models can only store numbers exactly up to 15 digits. A column of longer codes
is therefore read as text when every value is longer than that, or when a long
value starts with zero. Decimals and negative numbers are always measurements.


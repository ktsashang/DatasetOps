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
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs), or the web page at
[http://127.0.0.1:8000/app](http://127.0.0.1:8000/app).

### Settings in a .env file

The app needs no settings. To use PostgreSQL or an LLM, copy the example once and fill in
your values:

```bash
cp .env.example .env
chmod 600 .env
```

The app does not read `.env` by itself. Load it in the same terminal, from `backend/`,
each time before you start the app:

```bash
set -a; source .env; set +a
python -m uvicorn main:app
```

`set -a` passes every setting on to programs that you start, and `set +a` ends that. Put a
value in single quotes if it has spaces or characters such as `$`, `&` or `#`. After a
change, load the file and start the app again. Git ignores `.env` but not `.env.example`, so
never put a real value into the example.

## Saved datasets, runs and models

The app remembers datasets, training runs and models between visits. Descriptions are
in a database. The CSV and model files stay on disk in `backend/datasets/` and
`backend/models/`, under generated names. Git ignores all of them.

| Endpoint | What it does |
|---|---|
| `POST /datasets`, `GET /datasets` | Save a CSV, or list the saved ones |
| `GET /datasets/{id}`, `DELETE /datasets/{id}` | View or delete a dataset |
| `POST /datasets/{id}/plan`, `/train-baseline`, `/compare-models`, `/save-model` | Same as the endpoints that take a file |
| `POST /datasets/{id}/find-duplicates`, `/remove-duplicates`, `/recommend-cleaning`, `/apply-cleaning` | The same. They return a cleaned copy and never change the dataset |
| `POST /runs` | Train a saved dataset in the background |
| `GET /runs`, `GET /runs/{id}` | List the training history, or view one run |
| `GET /models`, `DELETE /models/{id}` | List or delete models |
| `POST /agent/sessions` and below | Let the agent prepare a dataset. See "AI agent" |

- **Datasets** are only kept if you save them, with "Save dataset" on the web page or
  `POST /datasets`. The exact bytes are stored, so training by ID gives the same result
  as uploading the file again.
- **Runs** are recorded for `train-baseline`, `compare-models` and `save-model`, also
  for files that are not saved. A run has the chosen and left-out columns, date formats,
  settings, scores and warnings. Failed runs have an error message. Neither the history
  nor the log contains rows from your data.
- **Deleting** a dataset or model removes its file, but keeps the run history. Nothing
  is ever deleted automatically.
- **Older models**, saved before there was a database, still predict by their ID. They
  are listed by date and size only, because the app does not open a model to list it.

- **Damaged models**: if a model file is cut off or is not a model, prediction answers
  with status 400 and asks you to train again. Not every changed byte can be noticed.

There are no user accounts. Anyone who can reach the server can see and delete
everything, so do not put it on a public network.

### Database

Without any settings, the app uses the SQLite file `backend/datasetops.db`. To use
PostgreSQL, set `DATABASE_URL` before you start the app, and never commit it:

```bash
export DATABASE_URL="postgresql://user:password@localhost/datasetops"
```

Migrations run when the app starts. If one fails, the app stops with an error and
changes nothing. After changing a table in `services/database.py`, create a migration
from `backend/` and check it before you use it:

```bash
alembic revision --autogenerate -m "describe the change"
```

## Background training

`POST /runs` takes `dataset_id` and the same form fields as `save-model`. It checks them,
answers with status 202 and a `run_id`, and trains later. `GET /runs/{run_id}` then shows
the `status` (`queued`, `running`, `succeeded` or `failed`), the `current_step`, and the
result or an error message. The web page does this for saved datasets. A file that is not
saved still trains directly, because the background would need a stored copy.

- **One at a time:** one worker thread inside the app trains the runs in order. Ten more
  can wait. After that, the answer is status 429.
- **Refused requests** create no run: 400 for choices that training would refuse, 404 for an
  unknown dataset, and 422 for a missing field or an unknown `task_type`.
- **Ctrl+C** stops the server within about 5 seconds and marks the unfinished runs as
  failed. A model that is being saved may finish first. If the disk or database hangs, or
  the server is killed, the next start marks the runs and removes their incomplete files.
- **Direct training cannot be stopped this way.** With the endpoints under `/datasets`, the
  server finishes the request first, so Ctrl+C can take as long as the training.
- **Database errors** do not stop the worker. If a result cannot be saved, its model file is
  removed and the run is marked as failed as soon as the database works again.

**Use a single server process.** The queue works with one worker only, so do not use
`--workers`. At startup the app locks its `backend/` folder, and a second copy stops with
"DatasetOps is already running". The lock ends with the process, even if it is killed. It
only notices copies in the same folder: never let two folders or computers share one
database.

**On Windows there is no lock.** The app starts with a warning instead. Do not start it
twice, because the second copy would mark the training runs of the first one as failed.

## AI agent

The agent looks at a saved dataset, proposes changes, waits for your decision, trains, and
explains the result. It works without an LLM. Use it on the web page under "AI agent", or
through the API.

```mermaid
flowchart TD
  S([POST /agent/sessions]) --> C[Choose a tool]
  C -->|tool call, or a tool that the rules still need| T[Run a read-only tool]
  T --> C
  C -->|nothing is missing| P[Propose actions of the LLM and the rules]
  P --> A{{You approve or reject each action}}
  A --> D[Apply to a new dataset]
  D --> Q[Add to the training queue]
  Q -->|queue is full| F{{Wait for a place}}
  F --> Q
  Q --> W{{Wait until training ends}}
  W --> E[Explain with stored results]
  E --> X([succeeded or failed])
  A -.->|cancel| Z([cancelled])
```

At the steps with pointed sides, the session is only stored. No thread waits for it.

| Endpoint | What it does |
|---|---|
| `GET /agent/llm` | Shows whether an LLM is set up, its server and its model. Never the key |
| `POST /agent/sessions` | Starts a session: `dataset_id`, `target_column`, optional `task_type`, `use_llm` (default `false`), `llm_server` and `llm_model` |
| `GET /agent/sessions`, `GET /agent/sessions/{id}` | List sessions, or show every step, proposal and LLM request |
| `POST /agent/sessions/{id}/decisions` | `{"decisions": [{"proposal_id": "...", "decision": "approve"}]}`, or `"reject"` |
| `POST /agent/sessions/{id}/cancel` | Ends a session without training |

- **Actions:** the agent can only propose to remove exact duplicate rows, and to include or
  exclude a column under the rules in "Choosing the columns yourself". Blanks are never
  filled in the dataset, because that would leak test data into training.
- **Rules are a safety net.** With an LLM, the rules still look for duplicate rows and for
  columns that need a review, and add what the LLM left out. `found_by` says who found a
  proposal: `llm`, `rules` or `both`. It is empty in sessions from before this was recorded.
- **Decisions** must cover every proposal, and are tried on the data first. If the approved
  actions cannot be trained together, the answer is status 400 and you can decide again.
  Sending the same decisions twice changes nothing. Different ones get status 409.
- **Rejecting everything still trains**, with the original dataset and the recommended
  columns. To avoid training, cancel. That works until the training is queued. A dataset
  that the session has already created is kept.
- **Removing duplicates** saves a new dataset with a `parent_dataset_id`. The original never
  changes. The rows are cut out of the original bytes, and the result is read again and
  compared. `NA` and empty cells count as the same.
- **After a restart**, sessions continue where they were. Only a training that was queued or
  running fails, as described above, and its session ends. Start a new session to try again.
- **Deleting a dataset** is always possible. A session that still needs it ends with an error.
- **Kept duplicates:** if exact copies of rows stay in the data, the app adds to every
  explanation that the score may look too good. Rows that differ only in a column that is not
  used, such as an ID, are not noticed.

On the web page, the address holds the ID of the open session, so a refresh comes back to it.
Choices that you have not sent are kept in the browser's `localStorage`, as the IDs of the
session and its proposals with "approve" or "reject", and removed when you send them or the
session ends. The page checks a waiting session every 3 seconds, so it also shows what you did
in another tab.

### Using an LLM

Set these before you start the app, for example in `.env`. Then tick "Use an LLM" on the web
page, or send `"use_llm": true` with the session:

```bash
LLM_BASE_URL=http://localhost:11434/v1   # any OpenAI-compatible server
LLM_MODEL=name-of-the-model
LLM_API_KEY=                             # only if the server needs one
```

- **Nothing leaves this computer without `use_llm: true`.** If it is missing, no LLM is set
  up, or the LLM fails, rules do the work and `method_reason` says why.
- **You agree to one server and one model.** They are recorded when a session starts, and
  compared before every request. If the scheme, host, port or model has changed, nothing more
  is sent and rules take over. A change of only the path or the key does not count. Sessions
  from before this was recorded use rules. With `llm_server` and `llm_model` you say what you
  have seen: if that is no longer true, the answer is status 409 and no session starts.
- **The LLM gets** column names, types, counts, percentages, and reasons and warnings written
  by this app. The first request already has the names, the training plan and the columns that
  are left out, for at most 60 columns. The rules use all columns. The LLM never gets rows, cell
  values or the filename. `llm_requests` in a session
  shows exactly what was sent. If a CSV has no header, its first row becomes the names, so
  do not use an LLM with such a file.
- **The LLM cannot change anything.** It can call five read-only tools and propose actions by
  column ID. The server checks each proposal, and you decide. Its reasons are still text from
  a model that may have read a misleading column name, so check the evidence.
- **If the LLM and the rules suggest the same column change**, it is shown once, with the LLM's
  reason if that is allowed, and the rules' finding as evidence. If they disagree about a
  column, only the rules' proposal is shown. Removing duplicates always has the app's text.
- **Refused suggestions** are listed in `refused_suggestions`, and on the page under
  "Suggestions the app refused". The app writes the reasons, such as "This column is already
  left out.", and never repeats the LLM's text there.
- **The LLM never writes numbers.** It is not told any score, and writes placeholders such as
  `{test_score}` that the server fills in. Text with a digit, a number word, a link or an
  unknown placeholder is replaced by the rule-based explanation, and `explanation_note` says
  why. Words without numbers, such as "excellent", are not checked. Before the check, two
  unusual hyphens (U+2010, U+2011) and two unusual spaces (U+00A0, U+202F) become ordinary ones.
  `llm_requests` keeps the original answer.
- **Limits per session:** 6 tool calls, 10 requests, 30 seconds per request and 120 seconds in
  total. They are counted in the database, so a restart does not reset them. Tools that the
  server runs by itself do not count. Several tool calls in one answer need only one request.
- **The address** must use https, except for localhost. Redirects, proxies and `.netrc` files
  are ignored, so the key only goes to that address. The key is never stored or logged.

### Where a paused session is stored

What happened is in the app's own tables. LangGraph's checkpoints only hold the session's ID
and next step, and are deleted when a session ends. With SQLite they are in
`datasetops.checkpoints.db`, next to the database. With PostgreSQL they are in the schema
`agent_checkpoints` of the same database, so its user needs the right to create a schema.
This part has not been tested with a real PostgreSQL server yet.

If a checkpoint is missing or damaged, only its session fails. A damaged file is renamed and
replaced. Keep both files together when you copy or restore the database.

## Identifier handling

A column needs identifier review if the quality analyzer flags it **or** its
name looks like an ID, an account number or a phone number. The name check also
catches repeated IDs, so identifiers are never automatically filled. Names that
ask a question, such as `has_id`, are ordinary columns.

Training, model comparison, saving and the training plan all choose columns with
the same function, `select_features()`. It leaves out:

- Columns whose name looks like an identifier, even if the values repeat.
- Columns where almost every value is a different UUID, whatever their name is.
- Columns of row numbers whose header is blank.
- Empty or constant columns, columns that only hold times such as `10:30`, and text
  with too many different values. If the text values are codes such as `AB101`, the
  reason says so, even when a few codes repeat.
- Date columns that mix several formats, or where every date is the same day.

An identifier name is ignored when the column has only one or two different
values, because a column such as `id_verified` cannot tell rows apart. A column
with one value is still left out as constant.

Some columns are used but need a person to check them. Each one gets a single
warning that suggests when to remove it:

- Consecutive whole numbers in any order, which may be row numbers. All rows are
  checked, including rows without a target, and a few blank cells are allowed.
- UUIDs that repeat, and short lists of codes that never repeat.

Many different values, or a name such as `token_count`, are not enough for a
warning. The plan has `needs_review` and `review_reason` for every column, and
the web page at [http://127.0.0.1:8000/app](http://127.0.0.1:8000/app) shows
them. Columns left out show the reason instead.

Postal codes such as `zip_code` are used as categories, because they are labels
and not amounts.

## Choosing the columns yourself

`plan`, `train-baseline`, `compare-models` and `save-model` accept two optional
form fields. Repeat a field once per column name. Names must match exactly and
may contain commas.

- `exclude_columns` removes a column that would be used.
- `include_columns` brings back an identifier or a column of row numbers. It is
  then used with a warning. Empty or constant columns, times and free text can
  never be included, so unique UUIDs cannot be either.

Choices that match the recommendation change nothing. The request fails with an
explanation if a name is unknown, is the target or is in both lists, if an
included column cannot be used, or if no column is left.

For every column, the plan has `can_change`, `user_choice` and `blocked_reason`,
which says why a column cannot be included. `can_change` looks at one column at a
time, so it does not know which column is the last one left. `general_warnings`
holds the warnings without the reviews that each column already shows.

On the web page, use the checkboxes in the plan. "Reset to recommended" undoes
your choices, and so does changing the file or the target. Training uses exactly
the plan on the screen.

If no column is left, `plan` still answers with status 400. The response then also
has `columns`, with the same details as a plan, so the page can show the table and
you can include an identifier.

## CSV formats

The file must be UTF-8. Cells may be separated by commas, semicolons or tabs. The
first of these that splits the header and each of the first 100 rows is used. If none
does, the file is read with commas, so text with semicolons in a one-column file stays
in one column. Downloaded files always use commas.

In a semicolon file, `57,690` can mean 57.69 or 57690. Columns with such numbers are
never converted. They stay text, which usually leaves them out of training, and a
warning asks you to save the file with decimal points. A target with such numbers is
refused, and prediction refuses them in a number column. Comma and tab files read `57,690` as 57690.

## Dates

Training splits each date column into year, month, day and weekday. A column counts as
dates if at least 90% of its values fit one of these formats:

| Format | Example |
|---|---|
| year-month-day | `2026-01-05` |
| day/month/year | `05/01/2026` |
| month/day/year | `01/05/2026` |
| day month year | `5 Jan 2026` |
| month day year | `Jan 5, 2026` |

Numbers may be separated by `-` or `/`. A time after the date is ignored. Dates with
dots, such as `05.01.2026`, and years with two digits are not recognized.

The format is chosen once, from all rows that have a target, and saved with the model.
`01/02/2026` fits two orders: the one that reads more values is used, and day first if
both read the same number. A warning says when the order was unclear, and when some
values fit only the other order.

Blank and invalid dates are filled with the median of the training rows. In prediction
they cause a warning, but if more than half of the dates in a column do not fit the
saved format, the file is refused.

**Check the order of day and month when you predict.** If a file uses the other order
and has no day above 12, the app cannot notice it. The result therefore shows how each
date was read, such as `joined: read as day/month/year`, and has it in `date_formats`.

**Predicting the future.** Rows are split into training and test rows at random, not by
date. The model can then learn from days later than the ones it is tested on, so the
scores can look too good if you want to predict future dates. The plan warns about this
whenever a date column is used.

Models saved before dates were supported still work, and ignore their date columns.

## Messy numbers

If at least 90% of a text column with more than 20 different values are numbers,
training reads it as a number column. Amounts such as `$1,200` and `₹12,34,567`
become numbers. Anything unclear, such as `unknown` or `1,20`, is treated as
blank, and a warning says how many cells and where the first one is.

## Cleaned files

`remove-duplicates` and `apply-cleaning` keep the original text of every cell
they were not asked to change, so `007` stays `007`. Cells with words such as
`NA` are written as empty cells.

On the web page, "Check and clean" shows what would change first. You then download a copy
with "cleaned" in its name. Your file and saved datasets stay as they are.

**Do not train with a file whose blanks were filled.** The filling uses all rows, so the test
rows would influence the training rows, and the score would look too good. Training fills
blanks by itself, and learns how from the training rows only.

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


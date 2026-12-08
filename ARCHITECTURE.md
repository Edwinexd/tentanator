# Tentanator architecture (model/controller split)

Tentanator is being re-shaped from a single Python CLI into a shared model with
two interchangeable controllers (clients):

```
                 ┌─────────────────────────────┐
                 │      backend/  (Rust)        │
                 │  Axum HTTP API = the model   │
                 │  domain · sampling · ICL ·   │
                 │  persistence · LLM clients   │
                 └──────────────┬──────────────┘
                                │ HTTP/JSON
                 ┌──────────────┴──────────────┐
                 │                              │
        ┌────────┴────────┐          ┌──────────┴──────────┐
        │  tui/  (Python) │          │  web/  (TanStack)   │
        │  Textual client │          │  React client       │
        └─────────────────┘          └─────────────────────┘
```

- **backend/** is the Rust + Axum service. Owns all domain logic and is the single source of
  truth: reads exam files, runs sampling, builds in-context-learning prompts,
  calls the LLM providers, persists exams and grading sessions to an embedded
  [Turso](https://github.com/tursodatabase/turso) database (the Rust SQLite
  rewrite), exports graded Excel. No business logic lives in the clients.
- **tui/** is the Python [Textual](https://textual.textualize.io/) app, a thin client
  over the HTTP API.
- **web/** is the TanStack Start React app, a thin client over the same HTTP API.

The original single-file Python app (`tentanator.py`, `sampling.py`, etc.) has
been removed; its behaviour now lives in `backend/`. The pre-rearchitecture code
is in git history, and the data it produced is still importable (see "Legacy
import" below).

## Scope changes from the legacy app

- **Fine-tuning is dropped.** ICL (few-shot prompting) is the only grading path.
  The old OpenAI fine-tuning flow and the JSONL training export are not ported.
- **Sampling is reduced to two embedding-based strategies**: `random` and
  `maximin` (max-spread / farthest-first). KMeans, IsolationForest+GMM, PCA and
  GPTSort are not ported.
- **Moodle combine, blank auto-zero and the global question bank are ported.**
  The two-file Moodle dump combine (`combine_moodle_dumps.py`) is now
  `POST /api/exam-files/combine-moodle`; unanswered responses are auto-zeroed so
  every student exports with a grade (was an in-grading sweep); the global
  question bank (search + auto-match) is back, but as a single **app-wide**
  resource managed in-app and stored in the DB (`/api/global-bank`, populated by
  CSV import) rather than the old per-workspace folder or remote URL. The legacy
  embedding-pre-compute scripts (`process_global.py`) are replaced by on-demand
  `reindex`; the gpt-4o-mini language detector is replaced by a Swedish-letter
  heuristic (overridable).

## LLM providers

- **Embeddings**: OpenAI `text-embedding-3-large` (for `maximin` sampling and the
  global question bank / auto-match).
- **Grading**: Cerebras `gpt-oss-120b` (OpenAI-compatible chat API,
  `reasoning_effort=high`), plus a low-effort summary pass to condense the
  reasoning chain. Keys come from `OPENAI_API_KEY` / `CEREBRAS_API_KEY`.

## Exams & sessions

An **exam** is the central object and owns everything durable: the response file
(`exam_file`), its column mapping (id / input / output), per-question config, the
grade scheme, and the single canonical grade set. Exams carry an optional
`course` tag for grouping and an `archived` flag.

A **session** is a lightweight named grading pass *under* an exam (table keyed by
`(exam, name)`). Every exam starts with a `default` session. Grades recorded in a
session land in the exam's one grade set, tagged with the session name (the
`session` column on `graded_items`), so sessions group/track work. They are not
separate grade sets. `GET /api/exams/{exam}/sessions` reports each session's
`graded_count`.

## State & concurrency

All exam state (exams, sessions, questions, graded items, embedding caches and
the cross-exam graded pool) lives in a single Turso database at
`<data_dir>/.tentanator.db` (`db.rs` defines the schema; vectors are stored as
f32 BLOBs). Only exam inputs (`exams/`) and exported Excel (`graded_exams/`)
stay as files. Data directory defaults to the repo root; override with
`TENTANATOR_DATA_DIR`.

**Concurrency**: the web app and TUI hit the store at the same time, so DB work
goes through one connection behind an async mutex, held only across DB calls and
released across LLM/file I/O. (Turso 0.4 still errors on concurrent
multi-connection writes; serializing the brief DB sections avoids that while
keeping LLM calls parallel. The lock can be relaxed as Turso's MVCC matures.)

**Transactions**: Turso 0.4 ends an open `BEGIN` when a result set is dropped
before it is exhausted, after which every write autocommits and the final
`COMMIT` fails. Single-row reads therefore go through `store::query_one`, which
drains the rest; never early-return from a bare `rows.next()` inside
`store::transaction`.

## Legacy import (on demand)

The backend does **not** import anything on startup and does not migrate old DB
rows. Start fresh. But the old Python-app on-disk data can be pulled into the
new format on request, so in-progress exams carry over. Each old session becomes
one exam (`session_name`->`name`, `csv_file`->`exam_file`) with a `default`
grading session; its graded items land in that session, caches and the graded
pool are merged. Existing exams/files are never overwritten (name collisions are
suffixed).

- **Loose sessions**: `GET /api/legacy-sessions` reports how many old
  `.tentanator_sessions/*.json` (active + `archive/`) sit at the data root;
  `POST /api/legacy-sessions/import` imports them (archived ones stay archived),
  preferring the side-car `<stem>.cache.json`, honouring embedded caches, and
  ignoring unknown legacy fields so partial files never fail.
- **Workspaces**: `GET /api/legacy-workspaces` lists leftover `workspaces/<name>/`
  folders; `POST /api/legacy-workspaces/{name}/import` imports their sessions as
  exams tagged `course = <name>`, copies their exam files into `exams/`, and
  merges their graded pool.

Covered by `backend` tests (`cargo test`): create/grade/load roundtrip, session
graded-count tracking, pool hydration across exams, BLOB vector roundtrip, and a
workspace import that creates an exam + default session and tags the course.

## HTTP API contract

JSON in/out. Base path `/api`. Errors return `{ "error": "..." }` with a 4xx/5xx
status.

### Health, legacy import & exam files
| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/health` | none | `{ "status": "ok" }` |
| GET | `/api/legacy-workspaces` | none | `[{ name, exams }]` (importable) |
| POST | `/api/legacy-workspaces/{name}/import` | none | `{ imported_exams[], imported_files, skipped_files }` |
| GET | `/api/legacy-sessions` | none | `{ count }` (loose `.tentanator_sessions/`) |
| POST | `/api/legacy-sessions/import` | none | `{ imported_exams[] }` |
| GET | `/api/exam-files` | none | `string[]` filenames in `exams/` |
| GET | `/api/scans` | none | `string[]` scanned PDF filenames in `scans/` |
| PUT | `/api/files/{kind}/{filename}` | raw bytes | `{ filename }` (`kind` ∈ `exams`/`scans`/`raw`) |
| POST | `/api/exam-files/combine-moodle` | `{ grades_file, responses_file, output_name? }` | `{ filename, students, questions, dropped_columns[] }` |
| GET | `/api/exam-files/{file}/columns` | none | `string[]` header names |
| GET | `/api/exam-files/{file}/rows` | none | `{ rows: object[] }` (cells as strings) |
| GET | `/api/exam-files/{file}/detect` | none | `DetectedColumns` (`Response N`/`Points N` pairing + id guess) |

### Exams
| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/exams?archived=false&course=` | none | `ExamSummary[]` (optional `course` filter) |
| POST | `/api/exams` | `CreateExam` (`exam_file`, columns, `name?`, `course?`, `daisy_link?`) | `Exam` (with `daisy_link`, linked to that Daisy sitting) |
| GET | `/api/exams/{name}` | none | `Exam` |
| PUT | `/api/exams/{name}` | `{ course? }` | `Exam` |
| DELETE | `/api/exams/{name}` | none | `204` |
| POST | `/api/exams/{name}/archive` | none | `204` |
| POST | `/api/exams/{name}/unarchive` | none | `204` |
| PUT | `/api/exams/{name}/columns` | `{ id_columns[]?, input_columns[], output_columns[] }` | `Exam` |

### Sessions (grading passes under an exam)
| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/exams/{name}/sessions` | none | `SessionSummary[]` (with `graded_count`) |
| POST | `/api/exams/{name}/sessions` | `{ name? }` | `Session` |
| DELETE | `/api/exams/{name}/sessions/{session}` | none | `204` (not `default`) |

### Grading workflow (per output column / question)
| Method | Path | Body | Returns |
|---|---|---|---|
| PUT | `/api/exams/{name}/questions/{col}` | `QuestionMeta` | `Question` |
| POST | `/api/exams/{name}/questions/{col}/sampling` | `{ algorithm, n_samples }` | `SamplingResult` |
| POST | `/api/exams/{name}/questions/{col}/grade` | `{ row_id, grade, session? }` | `Question` |
| DELETE | `/api/exams/{name}/questions/{col}/grade/{row_id}` | none | `Question` |
| POST | `/api/exams/{name}/questions/{col}/suggest` | `{ row_id }` | `AIGradeSuggestion` |
| POST | `/api/exams/{name}/questions/{col}/auto-match` | `{ language?, top_k? }` | `{ language, matches: GlobalBankMatch[] }` (bank match for this question) |
| GET | `/api/exams/{name}/questions/{col}/status` | none | `QuestionStatus` (graded counts, ICL readiness) |
| POST | `/api/exams/{name}/export` | none | graded `.xlsx` file (attachment, not JSON) |

`CreateExam = { exam_file, id_columns[], input_columns[], output_columns[], name?, course? }`
`QuestionMeta = { exam_question?, sample_answer?, global_question_id? }`
`grade.session` defaults to `"default"`; the session is created if absent.
`algorithm ∈ { "random", "maximin" }`.

Grades accept the legacy signed-sum syntax (`"2+1.5+2.5"`, `"7.5"`, `"2+2.5-0.5"`);
the backend validates and stores both the raw expression (for ICL context) and
the evaluated numeric total (for export).

### Scheme, results, import & engine exports

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/api/scheme/parse` | `{ text }` | `GradeScheme` (parse the readable DSL) |
| POST | `/api/scheme/emit` | `GradeScheme` | `{ text }` (emit the readable DSL) |
| PUT | `/api/exams/{name}/scheme` | `GradeScheme` | `204` |
| PUT | `/api/exams/{name}/questions-config` | `QuestionConfigUpdate[]` | `Exam` |
| GET | `/api/exams/{name}/results` | none | `ResultsResponse` |
| POST | `/api/exams/{name}/results` | `GradeScheme` | `ResultsResponse` (live preview of an unsaved scheme) |
| POST | `/api/exams/{name}/import/preview` | `ImportReq` | `ImportSummary` |
| POST | `/api/exams/{name}/import/apply` | `ImportReq` | `ImportSummary` |
| GET | `/api/exams/{name}/conflicts` | none | `GradeConflict[]` |
| POST | `/api/exams/{name}/conflicts/resolve` | `ResolveReq` | `204` |
| GET | `/api/exams/{name}/render-data` | none | `RenderData` (per-student renderer contract) |
| GET | `/api/exams/{name}/second-pass?margin=1` | none | `SecondPassReport` (students within `margin` points of a better grade, plus the scheme's `rounding`) |
| POST | `/api/exams/{name}/export/second-pass` | `{ margin? }` | second-pass review `.xlsx` (attachment) |
| POST | `/api/exams/{name}/second-pass/import` | `{ file, dry_run? }` | `SecondPassImport` (filled review sheet; overwrites, except changed-on-both-sides cells are queued as conflicts) |
| GET | `/api/exams/{name}/scans` | none | `ScanMatch[]` (every scan's cover ids vs the roster: `matches` only on an exact id match, plus `missing_ids`/`unexpected_ids`; waits for uncached decodes) |
| GET | `/api/exams/{name}/cover-scan` | none | `CoverStatus` (linked Daisy front-page scan; never blocks, `checking` while decoding) |
| PUT | `/api/exams/{name}/cover-scan` | `{ scanned_pdf: string \| null }` | `CoverStatus` (link or unlink the scan and start validating it) |
| POST | `/api/exams/{name}/export/daisy` | none | Daisy `id,grade` `.xlsx` (attachment) |
| POST | `/api/exams/{name}/export/csv` | none | per-question `.csv` (attachment) |
| POST | `/api/exams/{name}/export/results-pdf` | `{ scanned_pdf? }` | `202 PdfJob` (starts a background render, or returns the running one; PDF lands in `graded_exams/`) |
| GET | `/api/exams/{name}/export/results-pdf` | none | `PdfJob \| null` (the exam's latest render job) |
| GET | `/api/graded/{filename}` | none | streams a file from `graded_exams/` |

`ImportReq = { file, id_column?, mappings?: [{ column, output_col }], label? }`
(`id_column`/`mappings` may be omitted for a sheet with the export state column;
`ImportSummary` reports `snapshot` and the `mappings` actually used).
`ResolveReq = { output_col, row_id, choose }` (`choose ∈ existing | incoming`).

### iExam/Daisy integration (dsv-bridge)
| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/dsv/status` | none | `DsvStatus` (`enabled`, `reachable`, `configured`, `error`) |
| GET | `/api/dsv/courses?code=&semester=` | none | `DaisyCourse[]` (course offerings whose code matches; semester `HT2026`/`VT2027`, default the current one) |
| GET | `/api/dsv/sittings?momenttillf_id=` | none | `DaisySitting[]` (a Daisy course offering's sittings, each with its iExam course) |
| GET | `/api/dsv/iexam/courses/{course_id}/quizzes` | none | `IExamQuiz[]` |
| POST | `/api/dsv/iexam/fetch` | `IExamFetchRequest` (`cmid`, `output_name?`, `course?`, `sitting?`) | `IExamFetch` (grades + responses reports downloaded into `exams_in_raw/`, combined into `exams/` like `combine-moodle`; with the course and sitting the sheet is named after the sitting and `suggested_name`, `course` and `link` are returned for `POST /api/exams` with `daisy_link`) |
| GET | `/api/exams/{name}/daisy-link` | none | `DaisyLink \| null` |
| PUT | `/api/exams/{name}/daisy-link` | `DaisyLink \| null` | `DaisyLink \| null` (link or unlink the exam's Daisy sitting) |
| POST | `/api/exams/{name}/daisy/fetch-scan` | none | `CoverStatus` (sitting's scan downloaded into `scans/` and linked as the front-page scan) |
| GET | `/api/exams/{name}/daisy/preview` | none | `DaisyPreview` (grade rows, ungraded questions, cover state, results PDF, `blockers` / `pdf_blockers`, `can_submit_grades` / `can_upload_pdf`, `fingerprint`, past `submissions`) |
| POST | `/api/exams/{name}/iexam/points` | none | `IExamPoints` (pull points graded in iExam: the linked sitting's quiz is fetched into `exams_in_raw/iexam_points/` and merged three-way per cell against iExam as last read; `pulled` and `still_ungraded` per question, `conflicts` queued) |
| POST | `/api/exams/{name}/daisy/submit-grades` | `DaisySubmitRequest` (`fingerprint`, `mode`) | `DaisySubmission`; **writes to Daisy**, 409 unless every blocker is clear and the fingerprint is the current one |
| POST | `/api/exams/{name}/daisy/upload-pdf` | `DaisySubmitRequest` (`fingerprint`) | `DaisySubmission`; **writes to Daisy**, 409 unless every blocker and PDF blocker is clear and the fingerprint is the current one |

### Global question bank (app-wide; not exam/course-scoped)

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/global-bank` | none | `{ banks: [{ name, questions }], total_questions, indexed_vectors }` |
| POST | `/api/global-bank/import` | `{ file, bank? }` | `{ bank, imported }` (load a bank CSV into the DB, replacing that bank) |
| POST | `/api/global-bank/reindex` | none | `{ embedded, total_questions }` (embed all bank questions) |
| POST | `/api/global-bank/search` | `{ query, language?, top_k? }` | `{ language, matches: GlobalBankMatch[] }` |

The bank is a single app-wide library of reference questions, managed in-app and
stored in the database (`global_bank_questions`) - not fetched from any remote
URL. Populate it by uploading a CSV (`PUT /api/files/raw/{name}`, columns `id`,
`q_se`, `q_en`, `ans_se`, `ans_en`, `chapter`, `subject`, `type`) then
`POST /api/global-bank/import { file }`; re-importing a bank replaces it.
Questions are embedded with the sampling model and cached in
`global_bank_vectors` (`reindex` eagerly; `search`/`auto-match` lazily). `search`
detects the query language (Swedish-letter heuristic; overridable) and ranks by
cosine similarity; `auto-match` embeds up to ten of a question's student answers,
takes their centroid and ranks the bank, so a graded column's text / sample
answer / `global_question_id` can be filled from a match (applied via
`PUT .../questions/{col}`). Linking by the bank's `id` is what wires cross-exam
ICL (the graded pool). `GlobalBankMatch` is a ts-rs DTO.

## Examination engine (v2)

An examination is the central object: a roster + responses (the exam file), per-
question config, grades from any source, a grade scheme, and computed results.
Nothing about a specific exam's shape is hardcoded. Sections, question counts,
types and the grade formula are all per-examination config (`scheme.rs`).

- **Question config** (`PUT /api/exams/{name}/questions-config`): per question
  `var` (expression identifier), `group` (section tag), `qtype`, `max_points`,
  `position`, optional `estimate` expression. `qtype` drives the results-PDF
  layout: `mc`/`sc` go in the multiple-choice table, `essay`, `code` and untyped
  answers get their own block (`code` in monospace, with the line breaks
  Moodle's export flattens to space runs restored), `comment` is ungraded notes.
- **Grade scheme** (`PUT /api/exams/{name}/scheme`): tunable `constants`,
  named `vars` (expressions over question vars / prior vars / `groupsum("tag")`),
  and ordered guarded `rules` (`when <bool> -> <grade>`, first match wins).
  Expressions run via `evalexpr`. Reproduces PVT's gated ECTS rules; collapses to
  trivial for simple exams (tested against `reference/pvt/data/grades.json`).
  Optional `rounding` (DSL `round_up: 0.5 on total[, teori, ...]`): `points`
  added to one listed scheme var at a time (vars derived from it follow), best
  resulting grade wins. Targets must be scheme vars (groups via their
  `groupsum` var) and are required, so rounding never touches question points
  and cannot pass gates on other vars (an essay > 0). Totals and vars stay as
  graded; the raw grade is kept as `rounded_from`. On a plain total-threshold
  scheme, rounding `total` by `m` lifts exactly the students a margin-`m`
  second pass lists.
- **Results** (`GET …/results`, `POST …/results` for live preview with an
  unsaved scheme): `StudentResult[]` (id, grade, rounded_from, total,
  estimated, complete) +
  distribution + unresolved-conflict count.
- **Import & merge** (`POST …/import/preview`, `…/import/apply`): map a graded
  sheet's columns to questions; non-conflicting cells merge with `source`
  provenance, disagreements become `grade_conflicts`
  (`GET …/conflicts`, `POST …/conflicts/resolve`).
- **Export state column** (`snapshot.rs`): the graded export and the
  second-pass review sheet end with a `_tentanator_state` column holding, per
  row, base64 JSON `{ v, exam, id, cells }` of the grade cells as exported. On
  import this makes the merge three-way (export value, stored value, sheet
  value): a cell untouched in the sheet is never a conflict, one edited over a
  stored value unchanged since export overwrites it (`updated`), and only a cell
  changed on both sides is a conflict. It also carries the row id and question
  columns, so a graded import of such a sheet needs no manual mapping (clients
  preview with just `{ file }` and skip the mapping step when `snapshot` is
  true). State written for another exam is ignored. Sheets without the column
  (older exports, foreign files) keep the two-way behaviour.
- **Exports**: `…/export` (full graded xlsx), `…/export/daisy` (Daisy `id,grade`
  xlsx), `…/export/csv` (per-question), `…/export/results-pdf` (a background
  renderer job, see below). `GET …/render-data` is the per-student contract the renderer reads;
  both clients also render it as an in-app **Table** view (per-student ×
  per-question points, drill into each response, auto-zeroed columns included) so
  a graded exam can be inspected without exporting.
- **Second pass** (`GET …/second-pass?margin=`, `…/export/second-pass`,
  `…/second-pass/import`): students within `margin` points (default 1) of a
  better grade, closest first. Rules are arbitrary expressions, so the gap is
  found by simulation, not by reading thresholds (`scheme::grade_gap`): extra
  points are poured into question headroom (`max_points` minus current; estimated
  questions excluded) from each source (any question, each group, each question
  alone) and bisected to the cheapest amount that reaches a better grade. Gated
  rules are therefore handled too (a zero essay capping the grade shows up as a
  tiny lift on that essay). Grade order is the ECTS scale when every grade is on
  it, else first appearance in the rules with the default last (rule order alone
  is wrong: gate rules like `... -> F` usually come first). With `rounding` on,
  lifted points are evaluated with rounding applied and measured from the
  rounded grade, so the list is who is still borderline after rounding (the
  report carries `rounding` and both clients warn while it is on). Each student lists
  the questions with headroom, their responses, and the lift each one alone
  gives. The review sheet has one row per student: `ID`, grade, total, next
  grade and gap, then a response and a points column (headed by the exam's own
  input/output column names) for every question where some listed student has
  headroom, with headroom cells highlighted, and the export state column. The
  reviewer edits points in place; the state column tells which cells changed.
  Importing overwrites changed points with source `second-pass` (the reviewer
  is authoritative) and reports the resulting grade changes; points whose
  stored value also moved since export are queued as `grade_conflicts` instead
  (`conflicts` in the summary). The old one-row-per-(student, question) sheet
  with a `New points` column still imports. `dry_run` previews without writing.

### Results-PDF renderer (`results-renderer/`)

A separate Python service built on LaTeX/poppler/zxing/pikepdf, too heavy to reimplement
in Rust. `POST /render { exam, scanned_pdf? }` fetches `render-data` from the
backend, renders a LaTeX answer sheet per student (responses, marks, grade, a
Code128 id barcode). When a scanned exam PDF is provided in `data/scans/`, it
prepends each student's original cover page (matched by PDF417 barcode), then
concatenates to `graded_exams/<exam>_results.pdf`. Cover-barcode decodes (`POST /covers`, returning
the cover ids used to validate a scan against the exam roster) are slow on large scans, so
they are cached in memory and in `scans/.covers_cache.json` (keyed by file name,
mtime and size), surviving renderer restarts; the backend allows that call 15
minutes for a first decode.

**Front-page validation** (`backend/src/covers.rs`, issue #7): each exam can link
one Daisy front-page scan (`cover_scans` table, `PUT …/cover-scan`). The backend
compares the decoded cover ids (`POST /covers` returns `ids`) with the roster ids
(`row_id` over the exam's id columns): `CoverStatus.state` is `missing` (no scan
linked, or the file is gone), `checking` (decode running on its own task; the GET
never blocks and clients poll), `invalid` (ids differ; `missing_ids` lists
students without a cover, `unexpected_ids` covers not on the roster), `ready`
(id sets equal) or `unavailable` (renderer off or decode failed; retried on the
next request). Equal counts alone never make a scan `ready`. Decodes are cached
in memory by file name, size and mtime, so a replaced scan is re-checked, and the
roster is read on every request, so a changed exam file or id column
re-validates. Both clients show a persistent reminder on the exam until the
scan is `ready`, and offer "with cover pages" only then. Uploading is a client
state (the `PUT /api/files/scans/…` in flight). Rendering itself takes minutes for a few hundred
students, so it runs as a background job (`backend/src/pdf_jobs.rs`): `POST
…/export/results-pdf` spawns the `/render` call (allowed 30 minutes) and returns
a `PdfJob` at once; clients poll `GET …/export/results-pdf` (`status` ∈
`running`/`done`/`failed`, `filename` to fetch via `/api/graded/{filename}`,
`covers_missing`), so the page or screen can be left mid-render. One job per
exam is kept in memory (a second POST while running returns the running job); a
backend restart forgets it, but a finished PDF stays in `graded_exams/`. The backend reaches it via
`RENDERER_URL`. Generalized from `reference/pvt/scripts/01-03`.

### iExam/Daisy bridge (`dsv-bridge/`, issue #8)

A small Python service (FastAPI + [dsv-wrapper](https://github.com/Edwinexd/dsv-wrapper))
and the only component holding SU credentials (`SU_USERNAME`/`SU_PASSWORD`, given
to its container alone via `DSV_ENV_FILE`, default `.env.dsv`). It logs in through
SU's IdP and reads Daisy's course search and course *Examination* tab
(offerings, and their sittings each linked to its iExam course), iExam course
pages and quiz report downloads (the report page's GET download form, so the
files equal the manual Excel downloads), and Daisy's per-sitting scanned-exams
PDF (`skannadeTentor.jspa`, built on every request). Fetched files go into the
data dir (`exams_in_raw/`, `scans/`); everything else (exam to sitting links in
`daisy_links`, combining, naming, cover validation, the submission gate) is
backend logic in `backend/src/dsv.rs` and `routes.rs`. The backend reaches it via
`DSV_BRIDGE_URL`; unset, `GET /api/dsv/status` reports it disabled and both
clients hide the integration.

**New exam from Daisy.** On the new-exam page/screen you search the course code
(current semester unless given), pick the offering and the sitting (only sittings
held in iExam are listed) and fetch its iExam quiz. The sheet is named after the
sitting (`IDSV_HT2026_2026-12-07_0900-1200`), the name (`IDSV-HT2026-1207-0900-1200`)
and course are prefilled, and creating the exam stores its Daisy link
(`daisy_link`). The Integration tab only needs a picker to change or set a link by hand.

**Points graded in iExam.** When someone grades questions directly in iExam
after the exam was created, the Integration tab pulls them (`POST .../iexam/points`).
Each point cell is merged three-way (`snapshot::merge`): the base is iExam's value
as last read (`iexam_reads`, written on every pull; until a cell's first change
it is the exam's own sheet), `""` meaning no points yet (iExam's "Requires
grading" text never becomes a grade). Unchanged in iExam since the last read:
left alone, whatever was done here. Changed in iExam and untouched here
(including an answer that needed grading and is still ungraded here): taken.
Changed on both sides differently: an import conflict to review (which blocks
submitting); identically: nothing. The pull time is kept (`iexam_pulls`) and
shown on the Integration tab, with what was taken and what still needs grading.

**Submitting to Daisy** (grade import: `importeraBetyg.jspa` with `kolumnInnehall`
and `importMode`; graded-PDF upload: `laddaUppBetygsattaTentor.jspa`). Gates, all
enforced by the backend on every submit, not just shown by the clients:

- every student has every question graded (no estimates), no unresolved import
  conflicts, every student has a final grade, a sitting is linked, and the
  front pages are validated against the roster;
- for the PDF also: a results PDF rendered by this backend run with the linked
  scan's cover pages, none missing, every student, started after the last
  grading/scheme/config change;
- the request carries the preview's `fingerprint` (sitting, every id + grade,
  the PDF render), so anything changed since the user reviewed it is refused;
- one submission at a time; the bridge only sends files under `graded_exams/`
  (the grade sheet is kept in `graded_exams/daisy_submissions/`).

Every attempt, failures included, is logged in `daisy_submissions` and listed
on the Integration tab. The Daisy-format grade sheet export (`POST .../export/daisy`)
is refused the same way while any question still needs grading. Daisy's response
is only checked for an HTTP error, so check the result in Daisy after submitting.

## Quick start (Docker)

The whole stack runs from `docker-compose.yml`. You only need Docker.

```bash
# 1. (optional) API keys. Manual grading + random sampling work without them;
#    embeddings (maximin) and AI suggestions need them.
cp .env.example .env        # then edit in your OPENAI_API_KEY / CEREBRAS_API_KEY

# 2. Drop exam files (.xlsx / .csv) into the data dir (the repo root)
mkdir -p exams
cp /path/to/your-exam.xlsx exams/
#    For results PDFs with cover pages, also: cp scanned-exam.pdf scans/
#    (optional) iExam/Daisy: put SU_USERNAME/SU_PASSWORD in .env.dsv, or point
#    DSV_ENV_FILE at an existing file, e.g. ../dsv-wrapper/.env

# 3. Start the backend + web UI
docker compose up -d --build

# 4. Use it
open http://localhost:3000          # web UI (grade, sample, export)
docker compose run --rm tui         # interactive terminal UI

# graded exports appear in ./graded_exams/ ; the DB is ./.tentanator.db
# (the repo root is mounted into the backend at /workspace and used as the data
#  dir; legacy .tentanator_sessions/, workspaces/ and global_bank/ at the root are
#  importable on demand from the home screen - not on startup)

docker compose logs -f backend      # tail logs
docker compose down                 # stop everything
```

The interactive **TUI** is its own command (`docker compose run --rm tui`) rather
than part of `up`, because it needs a terminal. It starts the backend if it
isn't already running. Quit the TUI with `Ctrl+Q`.

Everything at the repo root (exams, graded exports, the Turso DB) persists on the
host. Files written by the backend container are root-owned; `sudo chown -R
"$USER" .` if you need to edit them directly.

**CI/CD**: `.github/workflows/ci.yml` runs `cargo test` and the web typecheck on
every push/PR, then on `master` and `v*` tags builds and publishes the
images to GHCR as `ghcr.io/<owner>/tentanator-{backend,web,tui,results-renderer,dsv-bridge}` (tagged
`latest`, the commit SHA, and the semver on tags). To run the published images
instead of building locally, point the `image:` keys in `docker-compose.yml` at
the GHCR tags and drop the `build:` lines.

## Running locally (without Docker)

Three processes (plus the optional iExam/Daisy bridge); keys come from the repo-root `.env` (the backend walks up to
find it).

```bash
# 1. Backend (serves the model on :8787). Point it at the repo root.
cd backend && TENTANATOR_DATA_DIR=.. cargo run        # or cargo run --release

# 2. TUI (separate terminal)
cd tui && python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
TENTANATOR_API=http://127.0.0.1:8787 python app.py

# 3. Web (separate terminal)
cd web && npm install
VITE_API_BASE=http://127.0.0.1:8787 npm run dev       # http://localhost:3000

# 4. (optional) iExam/Daisy bridge; start the backend with
#    DSV_BRIDGE_URL=http://127.0.0.1:8010
cd dsv-bridge && python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt -e ../../dsv-wrapper
SU_USERNAME=... SU_PASSWORD=... TENTANATOR_DATA_DIR=.. uvicorn server:app --port 8010
```

Backend tests: `cd backend && cargo test`.

# AGENTS.md

This file provides guidance to coding agents when working with code in this repository.

## Project Overview

Tentanator is an AI-powered exam grading system that combines manual grading with in-context learning (few-shot prompting). The workflow: grade sample responses manually → use graded examples as few-shot context → AI suggests grades for remaining responses via Cerebras inference. Works natively with Excel files (.xlsx) for both input and output.

## Current architecture (read ARCHITECTURE.md first)

The live system is a shared model with two interchangeable clients. See `ARCHITECTURE.md`:

- `backend/` (Rust + Axum) is the single source of truth. Owns all domain logic, persistence (Turso), sampling, ICL, LLM calls, exports. The HTTP API *is* the model.
- `tui/` (Python + Textual) is a thin client over the HTTP API.
- `web/` (TanStack Start + React) is a thin client over the same HTTP API.

The original single-file Python app (`tentanator.py` and friends) has been
removed; its logic now lives in `backend/`. The grade-parsing and sampling
ports note their provenance in code comments, and the on-disk data it produced
is still importable on demand (see ARCHITECTURE.md "Legacy import").

## Client parity (TUI ⇄ Web) is non-negotiable

**Core principle: the TUI must be able to do everything the Web GUI can, and vice versa.** The web is not the primary client with the TUI as a reduced companion; they are equals. Any user-facing capability shipped in `web/` is incomplete until the same task is doable in `tui/`, exactly as a backend route is incomplete until both clients cover it.

The TUI and Web never talk to each other; they are both thin clients over the backend. Parity has two layers, both required:

- **Contract parity** means both clients fully and correctly cover the backend contract. The backend is authoritative; no business logic lives in a client.
- **Capability parity** means any task a user can complete in the Web GUI can also be completed in the TUI. Covering a route in `api.py` is necessary but not sufficient: the capability must be reachable through the TUI's own UI, not just its API layer.

Rules when touching the contract:

- Adding or changing a backend route (`backend/src/routes.rs`) is incomplete until **both** `web/src/lib/api.ts` and `tui/api.py` are updated and the `ARCHITECTURE.md` contract tables list it, or the omission is added to the explicit parity allowlist with a reason.
- DTO shapes are generated from the Rust structs via ts-rs. Do not hand-edit `web/src/lib/generated/`; change the struct and run `cd backend && cargo test export_bindings`. The TUI consumes the same JSON; keep its types in sync.
- A change is "done" only when the backend, both client API layers, and the `ARCHITECTURE.md` contract tables all agree.
- A consumer may intentionally omit an endpoint (e.g. browser-only blob downloads). Record such exclusions in `ALLOW_MISSING` rather than leaving them as silent gaps.

Enforcement: `scripts/check_api_parity.py` extracts the `(method, path)` surface from `routes.rs`, both clients, and the doc tables, and fails if any drifts. It runs in CI (`py-check`); run it locally after any contract change. It is the cheapest layer. A backend-emitted OpenAPI spec with generated clients, then conformance tests driven from it, are the stronger follow-ons. Do not let the TUI or the docs fall behind the Web client. Note the script checks **contract** parity only; **capability** parity (every GUI feature having a TUI equivalent) is not machine-checked, so it is on you when shipping any user-facing feature.

Capability parity status: the TUI now covers the full Web feature set, including scheme + question-config editor (incl. `round_up: <points> on <vars>` grade rounding, shown as "rounded from X" in results and the table), grade import with conflict resolution (auto-mapped, three-way merge for sheets carrying the export state column), results table, full graded table view (per-student × per-question points from `GET .../render-data`, drill into each response, incl. auto-zeroed columns), context columns while grading (ephemeral, client-only pick of extra columns to read alongside the response, with no contract change), results PDF with cover pages (rendered as a background job both clients poll, so the page can be left), Daisy front-page scan validation (scan linked per exam, cover IDs checked id-by-id against the roster in the backend, missing/unexpected IDs listed, persistent reminder until valid), iExam/Daisy integration via the `dsv-bridge` (new exam from Daisy: course + sitting picked, iExam quiz fetched and combined, exam created already linked to its sitting; fetch the Daisy scan into cover validation; pull points graded in iExam afterwards (three-way merge per cell against iExam as last read: iExam-only changes taken, both-sided changes become conflicts); report grades / upload the graded PDF to Daisy, refused by the backend while any question needs grading or any other blocker remains and a reviewed-preview fingerprint; every attempt logged), second pass (students within a margin of a better grade: view with inline regrade, review-sheet export, dry-run + apply import), per-question settings, Daisy/CSV exports, course editing, named sessions, ungrade, archive/unarchive, workspace import, and column auto-detect. To keep both clients thin, the readable scheme DSL parse/emit (`POST /api/scheme/parse`, `/api/scheme/emit`) and the `Response N`/`Points N` column heuristic (`GET /api/exam-files/{file}/detect`) live in the backend, not in either client. Remaining backend routes deliberately surfaced in neither UI: exam and session deletion (destructive; archive covers the common case). Add to both clients together if/when needed.

## Development & commands

ARCHITECTURE.md is authoritative for the running system: the HTTP API contract,
the examination engine, exams/sessions, and how to run the stack (Docker quick
start and the three-process local setup). Read it first.

```bash
# Backend (the model): tests and DTO bindings
cd backend && cargo test                     # unit + roundtrip tests
cd backend && cargo test export_bindings     # regen web/src/lib/generated/ from Rust structs
cd backend && cargo clippy --all-targets     # lint

# Contract parity (runs in CI as py-check); run after any contract change
python scripts/check_api_parity.py

# TUI client (Python + Textual)
cd tui && pip install -r requirements.txt && python app.py

# Web client (TanStack Start + React)
cd web && npm install && npm run dev

# Results-PDF renderer (Python, LaTeX/poppler-heavy)
cd results-renderer && pip install -r requirements.txt
```

## Code Style

- **Rust (`backend/`)**: keep `cargo clippy` clean; domain logic stays here, not
  in clients. DTOs that cross the wire derive ts-rs bindings. Change the struct
  and run `cargo test export_bindings`, never hand-edit `web/src/lib/generated/`.
- **Python (`tui/`, `results-renderer/`, `scripts/`)**: type hints on all
  functions, dataclasses for data structures, async/await for I/O. Keep pylint
  clean (100 char line length); run pylint in the background so it does not flood
  the terminal, as the last step before finishing.
- **TypeScript (`web/`)**: consume the generated DTOs; gate on `tsc`.
- All files end with a final newline.

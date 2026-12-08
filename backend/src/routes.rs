//! HTTP routes. DB work goes through the shared mutexed connection
//! (`s.db().await`), held only across DB calls and released across LLM/file I/O.
//! All business logic lives in `store`, `sampling`, `grade`, `llm`.
//!
//! An exam is the central object (`/api/exams/{name}/...`); sessions are
//! lightweight grading passes under an exam. Exam *files* on disk live under
//! `/api/exam-files`.

use std::collections::HashMap;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tower_http::cors::CorsLayer;

use crate::config::Config;
use crate::domain::{
    self, AIGradeSuggestion, Exam, ExamSummary, GradedItem, QuestionGrades, Session, SessionSummary,
};
use crate::error::{AppError, AppResult};
use crate::grade::validate_grade;
use crate::sampling::{self, Algorithm};
use crate::scheme::{self, GradeScheme, StudentResult};
use crate::snapshot::{self, Merge};
use crate::covers::{self, CoverState, CoverStatus};
use crate::dsv::{
    self, DaisyAction, DaisyLink, DaisyPreview, DaisySitting, DaisySubmission, DaisySubmitRequest,
    DsvStatus, IExamFetch, IExamQuiz,
};
use crate::pdf_jobs::{self, PdfJob};
use crate::{detect, global_bank, llm, moodle, scheme_text, second_pass, store, workspace, AppState};

const NUM_REPRESENTATIVE_SAMPLES: usize = 5;
const DEFAULT_SESSION: &str = "default";
const XLSX_MIME: &str = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";

/// Build an attachment response so the browser downloads the file.
fn download(filename: &str, content_type: &str, bytes: Vec<u8>) -> Response {
    (
        [
            (header::CONTENT_TYPE, content_type.to_string()),
            (
                header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"{filename}\""),
            ),
        ],
        bytes,
    )
        .into_response()
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/api/health", get(health))
        .route("/api/legacy-workspaces", get(list_legacy_workspaces))
        .route("/api/legacy-workspaces/{name}/import", post(import_workspace))
        .route("/api/legacy-sessions", get(legacy_sessions_info))
        .route("/api/legacy-sessions/import", post(import_legacy_sessions))
        .route("/api/exam-files", get(list_exam_files))
        .route("/api/scans", get(list_scans))
        .route(
            "/api/files/{kind}/{filename}",
            put(upload_file).layer(DefaultBodyLimit::max(512 * 1024 * 1024)),
        )
        .route("/api/exam-files/combine-moodle", post(combine_moodle))
        .route("/api/exam-files/{file}/columns", get(exam_columns))
        .route("/api/exam-files/{file}/rows", get(exam_rows))
        .route("/api/exam-files/{file}/detect", get(detect_columns))
        .route("/api/scheme/parse", post(scheme_parse))
        .route("/api/scheme/emit", post(scheme_emit))
        .route("/api/global-bank", get(global_bank_status))
        .route("/api/global-bank/import", post(global_bank_import))
        .route("/api/global-bank/reindex", post(global_bank_reindex))
        .route("/api/global-bank/search", post(global_bank_search))
        .route("/api/exams", get(list_exams).post(create_exam))
        .route(
            "/api/exams/{name}",
            get(get_exam).put(update_exam).delete(delete_exam),
        )
        .route("/api/exams/{name}/archive", post(archive_exam))
        .route("/api/exams/{name}/unarchive", post(unarchive_exam))
        .route("/api/exams/{name}/columns", put(update_exam_columns))
        .route(
            "/api/exams/{name}/sessions",
            get(list_sessions).post(create_session),
        )
        .route("/api/exams/{name}/sessions/{session}", delete(delete_session))
        .route("/api/exams/{name}/questions/{col}", put(put_question))
        .route("/api/exams/{name}/questions/{col}/sampling", post(run_sampling))
        .route("/api/exams/{name}/questions/{col}/grade", post(grade_item))
        .route(
            "/api/exams/{name}/questions/{col}/grade/{row_id}",
            delete(ungrade_item),
        )
        .route("/api/exams/{name}/questions/{col}/suggest", post(suggest))
        .route(
            "/api/exams/{name}/questions/{col}/auto-match",
            post(auto_match),
        )
        .route("/api/exams/{name}/questions/{col}/status", get(question_status))
        .route("/api/exams/{name}/scheme", put(put_scheme))
        .route("/api/exams/{name}/questions-config", put(put_questions_config))
        .route("/api/exams/{name}/results", get(get_results).post(preview_results))
        .route("/api/exams/{name}/import/preview", post(import_preview))
        .route("/api/exams/{name}/import/apply", post(import_apply))
        .route("/api/exams/{name}/conflicts", get(get_conflicts))
        .route("/api/exams/{name}/conflicts/resolve", post(resolve_conflict))
        .route("/api/exams/{name}/export", post(export))
        .route("/api/exams/{name}/export/daisy", post(export_daisy_route))
        .route("/api/exams/{name}/export/csv", post(export_csv_route))
        .route("/api/exams/{name}/render-data", get(render_data))
        .route("/api/exams/{name}/second-pass", get(second_pass_report))
        .route("/api/exams/{name}/second-pass/import", post(second_pass_import))
        .route("/api/exams/{name}/export/second-pass", post(export_second_pass))
        .route("/api/exams/{name}/scans", get(list_exam_scans))
        .route("/api/exams/{name}/cover-scan", get(get_cover_scan).put(set_cover_scan))
        .route("/api/exams/{name}/daisy-link", get(get_daisy_link).put(set_daisy_link))
        .route("/api/exams/{name}/daisy/fetch-scan", post(daisy_fetch_scan))
        .route("/api/exams/{name}/daisy/preview", get(daisy_preview))
        .route("/api/exams/{name}/iexam/points", post(iexam_points))
        .route("/api/exams/{name}/daisy/submit-grades", post(daisy_submit_grades))
        .route("/api/exams/{name}/daisy/upload-pdf", post(daisy_upload_pdf))
        .route("/api/dsv/status", get(dsv_status))
        .route("/api/dsv/sittings", get(dsv_sittings))
        .route("/api/dsv/iexam/courses/{course_id}/quizzes", get(dsv_iexam_quizzes))
        .route("/api/dsv/iexam/fetch", post(dsv_iexam_fetch))
        .route("/api/dsv/courses", get(dsv_courses))
        .route(
            "/api/exams/{name}/export/results-pdf",
            get(results_pdf_job).post(export_results_pdf),
        )
        .route("/api/graded/{filename}", get(download_graded))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

// ---------------------------------------------------------------------------
// Request DTOs
// ---------------------------------------------------------------------------

#[derive(Deserialize, Default)]
struct ListQuery {
    #[serde(default)]
    archived: bool,
    #[serde(default)]
    course: Option<String>,
}

#[derive(Deserialize)]
struct CreateExam {
    exam_file: String,
    id_columns: Vec<String>,
    input_columns: Vec<String>,
    output_columns: Vec<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    course: Option<String>,
    /// Daisy sitting to link the new exam to (from an iExam fetch).
    #[serde(default)]
    daisy_link: Option<DaisyLink>,
}

#[derive(Deserialize)]
struct ExamMeta {
    course: Option<String>,
}

#[derive(Deserialize)]
struct CreateSessionReq {
    #[serde(default)]
    name: Option<String>,
}

#[derive(Deserialize)]
struct QuestionMeta {
    exam_question: Option<String>,
    sample_answer: Option<String>,
    global_question_id: Option<String>,
}

#[derive(Deserialize)]
struct SamplingReq {
    algorithm: Algorithm,
    n_samples: Option<usize>,
}

#[derive(Deserialize)]
struct GradeReq {
    row_id: String,
    grade: String,
    #[serde(default)]
    session: Option<String>,
}

#[derive(Deserialize)]
struct SuggestReq {
    row_id: String,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn exam_data(
    config: &Config,
    exam: &Exam,
) -> AppResult<(Vec<HashMap<String, String>>, Vec<String>)> {
    let path = store::resolve_exam_path(config, &exam.exam_file).ok_or_else(|| {
        AppError::NotFound(format!("exam file '{}' not found", exam.exam_file))
    })?;
    let rows = store::read_exam_data(&path)?;
    let cols = store::get_exam_columns(&path)?;
    Ok((rows, cols))
}

async fn load_exam_or_404(s: &AppState, name: &str) -> AppResult<Exam> {
    let conn = s.db().await;
    store::load_exam(&conn, name)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("exam '{name}' not found")))
}

/// Seed prefilled/auto-zero grades for every output column, then reload so the
/// caller sees the seeded grades. Idempotent; run before results/export so
/// unanswered responses always carry a `0`.
async fn seed_and_reload(
    s: &AppState,
    exam: &Exam,
    rows: &[HashMap<String, String>],
) -> AppResult<Exam> {
    {
        let conn = s.db().await;
        store::seed_prefilled_grades(&conn, exam, rows, &exam.output_columns).await?;
    }
    load_exam_or_404(s, &exam.name).await
}

fn no_question(col: &str) -> AppError {
    AppError::NotFound(format!("question '{col}' not found"))
}

// ---------------------------------------------------------------------------
// Health & exam files (on disk)
// ---------------------------------------------------------------------------

async fn health() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

// ---------------------------------------------------------------------------
// Legacy import (old Python-app data -> new format, on demand). Not run on
// startup; the user triggers it from the home screen.
// ---------------------------------------------------------------------------

async fn list_legacy_workspaces(
    State(s): State<AppState>,
) -> Json<Vec<workspace::WorkspaceInfo>> {
    Json(workspace::list_importable(&s.config))
}

async fn import_workspace(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<Json<workspace::ImportResult>> {
    let conn = s.db().await;
    Ok(Json(workspace::import_workspace(&conn, &s.config, &name).await?))
}

/// How many loose legacy sessions sit at the data root (`.tentanator_sessions/`).
async fn legacy_sessions_info(State(s): State<AppState>) -> Json<Value> {
    let active = store::count_session_files(&s.config.sessions_dir());
    let archived = store::count_session_files(&s.config.archive_dir());
    Json(json!({ "count": active + archived }))
}

/// Import the loose root-level `.tentanator_sessions/` (active + archive) plus
/// the root graded pool into the new exam-centric store.
async fn import_legacy_sessions(State(s): State<AppState>) -> AppResult<Json<Value>> {
    let conn = s.db().await;
    let mut imported = store::import_session_dir(&conn, &s.config.sessions_dir(), false).await?;
    imported.extend(store::import_session_dir(&conn, &s.config.archive_dir(), true).await?);
    store::import_pool_dir(&conn, &s.config.graded_pool_dir()).await?;
    Ok(Json(json!({ "imported_exams": imported })))
}

async fn list_exam_files(State(s): State<AppState>) -> Json<Vec<String>> {
    Json(store::list_exam_files(&s.config))
}

async fn list_scans(State(s): State<AppState>) -> Json<Vec<String>> {
    Json(store::list_pdf_files(&s.config))
}

/// Upload a file (raw body) into exams/ or scans/. The filename is reduced to a
/// basename (no path traversal). Used by the web/TUI file pickers.
async fn upload_file(
    State(s): State<AppState>,
    Path((kind, filename)): Path<(String, String)>,
    body: Bytes,
) -> AppResult<Json<Value>> {
    let dir = match kind.as_str() {
        "exams" => s.config.exams_dir(),
        "scans" => s.config.data_dir.join("scans"),
        "raw" => s.config.raw_dir(),
        _ => {
            return Err(AppError::BadRequest(
                "kind must be 'exams', 'scans' or 'raw'".into(),
            ))
        }
    };
    let fname = std::path::Path::new(&filename)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .ok_or_else(|| AppError::BadRequest("invalid filename".into()))?;
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join(fname), &body)?;
    Ok(Json(json!({ "filename": fname })))
}

async fn exam_columns(
    State(s): State<AppState>,
    Path(file): Path<String>,
) -> AppResult<Json<Vec<String>>> {
    let path = store::resolve_exam_path(&s.config, &file)
        .ok_or_else(|| AppError::NotFound(format!("exam file '{file}' not found")))?;
    Ok(Json(store::get_exam_columns(&path)?))
}

async fn exam_rows(
    State(s): State<AppState>,
    Path(file): Path<String>,
) -> AppResult<Json<Value>> {
    let path = store::resolve_exam_path(&s.config, &file)
        .ok_or_else(|| AppError::NotFound(format!("exam file '{file}' not found")))?;
    let rows = store::read_exam_data(&path)?;
    Ok(Json(json!({ "rows": rows })))
}

/// Heuristically pair `Response N` / `Points N` columns and guess the id column
/// (shared by both clients' new-exam / add-questions flows).
async fn detect_columns(
    State(s): State<AppState>,
    Path(file): Path<String>,
) -> AppResult<Json<detect::DetectedColumns>> {
    let path = store::resolve_exam_path(&s.config, &file)
        .ok_or_else(|| AppError::NotFound(format!("exam file '{file}' not found")))?;
    let cols = store::get_exam_columns(&path)?;
    Ok(Json(detect::detect_question_pairs(&cols)))
}

#[derive(Deserialize)]
struct CombineMoodleReq {
    grades_file: String,
    responses_file: String,
    #[serde(default)]
    output_name: Option<String>,
}

#[derive(Serialize)]
struct CombineMoodleResp {
    filename: String,
    students: usize,
    questions: usize,
    dropped_columns: Vec<String>,
}

/// Combine two raw Moodle exports (a grades file + a responses file) into one
/// compiled exam sheet under `exams/`, ready to create an exam from. Inputs are
/// looked up in `exams_in_raw/` then `exams/`; upload them with
/// `PUT /api/files/raw/{filename}` first. The output pairs `Response N` /
/// `Points N` columns, joined on `Daisy ID`.
async fn combine_moodle(
    State(s): State<AppState>,
    Json(req): Json<CombineMoodleReq>,
) -> AppResult<Json<CombineMoodleResp>> {
    combine_files(&s.config, &req.grades_file, &req.responses_file, req.output_name.as_deref())
        .map(Json)
}

/// Combine a grades + responses Moodle export pair (looked up in
/// `exams_in_raw/`, then `exams/`) into one exam sheet in `exams/`.
fn combine_files(
    config: &Config,
    grades_file: &str,
    responses_file: &str,
    output_name: Option<&str>,
) -> AppResult<CombineMoodleResp> {
    let resolve = |name: &str| -> AppResult<std::path::PathBuf> {
        let base = std::path::Path::new(name)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(name);
        for dir in [config.raw_dir(), config.exams_dir()] {
            let p = dir.join(base);
            if p.exists() {
                return Ok(p);
            }
        }
        Err(AppError::NotFound(format!(
            "file '{name}' not found in exams_in_raw/ or exams/"
        )))
    };
    let grades = resolve(grades_file)?;
    let responses = resolve(responses_file)?;

    let result = moodle::combine(&grades, &responses)?;

    // Output name: explicit, else derived from the grades filename (strip the
    // -grades marker), else "combined".
    let stem = std::path::Path::new(grades_file)
        .file_stem()
        .and_then(|x| x.to_str())
        .unwrap_or("combined");
    let derived = stem
        .replace("-grades", "")
        .replace("_grades", "")
        .replace("grades", "");
    let derived = derived.trim_matches(|c| c == '-' || c == '_' || c == ' ');
    let base = output_name
        .map(str::trim)
        .map(|x| x.strip_suffix(".xlsx").or_else(|| x.strip_suffix(".XLSX")).unwrap_or(x))
        .filter(|x| !x.is_empty())
        .unwrap_or(if derived.is_empty() { "combined" } else { derived });
    let filename = format!("{}.xlsx", store::sanitize_name(base));
    store::write_xlsx(&config.exams_dir().join(&filename), &result.headers, &result.rows)?;

    Ok(CombineMoodleResp {
        filename,
        students: result.students,
        questions: result.questions,
        dropped_columns: result.dropped_columns,
    })
}

#[derive(Deserialize)]
struct SchemeTextReq {
    #[serde(default)]
    text: String,
}

#[derive(Serialize)]
struct SchemeTextResp {
    text: String,
}

/// Parse the readable scheme DSL into a `GradeScheme` (grammar owned by the
/// backend so the clients stay thin).
async fn scheme_parse(Json(req): Json<SchemeTextReq>) -> AppResult<Json<GradeScheme>> {
    scheme_text::parse_scheme(&req.text)
        .map(Json)
        .map_err(AppError::BadRequest)
}

/// Emit a `GradeScheme` back to the readable DSL (exact inverse of parse).
async fn scheme_emit(Json(scheme): Json<GradeScheme>) -> Json<SchemeTextResp> {
    Json(SchemeTextResp { text: scheme_text::emit_scheme(&scheme) })
}

// ---------------------------------------------------------------------------
// Global question bank (app-wide; not exam/course-scoped)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct SearchReq {
    query: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    top_k: Option<usize>,
}

#[derive(Deserialize)]
struct AutoMatchReq {
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    top_k: Option<usize>,
}

#[derive(Deserialize)]
struct BankImportReq {
    file: String,
    #[serde(default)]
    bank: Option<String>,
}

/// All bank questions from the DB.
async fn load_banks(s: &AppState) -> AppResult<Vec<domain::BankQuestion>> {
    let conn = s.db().await;
    store::load_bank_questions(&conn).await
}

/// Embed and cache any bank question that has text in `lang` but no cached
/// vector yet. Returns (vectors-for-lang, newly_embedded). The DB lock is
/// released across the embedding calls, per the concurrency discipline.
async fn index_bank_lang(
    s: &AppState,
    banks: &[domain::BankQuestion],
    lang: &str,
) -> AppResult<(HashMap<(String, String), Vec<f32>>, usize)> {
    let mut cache = {
        let conn = s.db().await;
        store::load_bank_vectors(&conn, lang).await?
    };
    let todo: Vec<&domain::BankQuestion> = banks
        .iter()
        .filter(|q| {
            !q.text(lang).is_empty() && !cache.contains_key(&(q.bank.clone(), q.qid.clone()))
        })
        .collect();
    let mut embedded = 0usize;
    if !todo.is_empty() {
        let texts: Vec<String> = todo.iter().map(|q| q.text(lang).to_string()).collect();
        let embs = llm::embed_many(&s.config, &s.http, &texts).await;
        let conn = s.db().await;
        for (q, emb) in todo.iter().zip(embs) {
            if let Some(v) = emb {
                store::put_bank_vector(&conn, &q.bank, &q.qid, lang, &v).await?;
                cache.insert((q.bank.clone(), q.qid.clone()), v);
                embedded += 1;
            }
        }
    }
    Ok((cache, embedded))
}

/// Bank overview: per-bank question counts plus how many vectors are indexed.
async fn global_bank_status(State(s): State<AppState>) -> AppResult<Json<Value>> {
    let conn = s.db().await;
    let counts = store::bank_counts(&conn).await?;
    let total: usize = counts.iter().map(|(_, n)| n).sum();
    let bank_list: Vec<Value> = counts
        .into_iter()
        .map(|(name, questions)| json!({ "name": name, "questions": questions }))
        .collect();
    let indexed = store::count_bank_vectors(&conn).await?;
    Ok(Json(json!({
        "banks": bank_list,
        "total_questions": total,
        "indexed_vectors": indexed,
    })))
}

/// Import a bank CSV into the DB, fully replacing that bank. The file is looked
/// up in `exams_in_raw/` then `exams/` (upload it with `PUT /api/files/raw/...`).
/// `bank` defaults to the file stem.
async fn global_bank_import(
    State(s): State<AppState>,
    Json(req): Json<BankImportReq>,
) -> AppResult<Json<Value>> {
    let base = std::path::Path::new(&req.file)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(req.file.as_str());
    let path = [s.config.raw_dir(), s.config.exams_dir()]
        .into_iter()
        .map(|d| d.join(base))
        .find(|p| p.exists())
        .ok_or_else(|| {
            AppError::NotFound(format!("file '{}' not found in exams_in_raw/ or exams/", req.file))
        })?;
    let bank = req
        .bank
        .as_deref()
        .map(str::trim)
        .filter(|b| !b.is_empty())
        .map(store::sanitize_name)
        .unwrap_or_else(|| {
            store::sanitize_name(
                path.file_stem().and_then(|x| x.to_str()).unwrap_or("bank"),
            )
        });

    let questions = global_bank::parse_bank_csv(&path, &bank)?;
    let imported = {
        let conn = s.db().await;
        // Replace the bank atomically: a failure mid-repopulate must not leave
        // the bank deleted-but-empty.
        store::transaction(&conn, async {
            store::delete_bank(&conn, &bank).await?;
            for q in &questions {
                store::upsert_bank_question(&conn, q).await?;
            }
            Ok::<_, AppError>(())
        })
        .await?;
        questions.len()
    };
    Ok(Json(json!({ "bank": bank, "imported": imported })))
}

/// (Re)embed all bank questions in both languages.
async fn global_bank_reindex(State(s): State<AppState>) -> AppResult<Json<Value>> {
    let banks = load_banks(&s).await?;
    let (_, en) = index_bank_lang(&s, &banks, "en").await?;
    let (_, se) = index_bank_lang(&s, &banks, "se").await?;
    Ok(Json(json!({ "embedded": en + se, "total_questions": banks.len() })))
}

/// Semantic search over the bank: detect (or take) the query language, embed it,
/// rank the bank by cosine similarity, return the top matches.
async fn global_bank_search(
    State(s): State<AppState>,
    Json(req): Json<SearchReq>,
) -> AppResult<Json<Value>> {
    if req.query.trim().is_empty() {
        return Err(AppError::BadRequest("query is required".into()));
    }
    let banks = load_banks(&s).await?;
    let lang = match req.language.as_deref() {
        Some(l) if !l.trim().is_empty() => global_bank::norm_lang(Some(l)),
        _ => global_bank::detect_language(&req.query),
    };
    let (vectors, _) = index_bank_lang(&s, &banks, lang).await?;
    let qvec = llm::embed(&s.config, &s.http, &req.query).await?;
    let k = req.top_k.unwrap_or(5).clamp(1, 50);
    let matches = global_bank::rank(&qvec, &banks, &vectors, k);
    Ok(Json(json!({ "language": lang, "matches": matches })))
}

/// Auto-match a question against the bank: embed up to 10 of this column's
/// student answers, take their centroid, and rank the bank by cosine. The client
/// applies a chosen match via `PUT .../questions/{col}`.
async fn auto_match(
    State(s): State<AppState>,
    Path((name, col)): Path<(String, String)>,
    Json(req): Json<AutoMatchReq>,
) -> AppResult<Json<Value>> {
    let exam = load_exam_or_404(&s, &name).await?;
    let question = exam.questions.get(&col).ok_or_else(|| no_question(&col))?;
    let input_column = question.input_column.clone();
    let lang = global_bank::norm_lang(req.language.as_deref());

    let (rows, _) = exam_data(&s.config, &exam)?;
    let samples: Vec<String> = rows
        .iter()
        .filter_map(|r| {
            let t = r.get(&input_column).cloned().unwrap_or_default();
            domain::is_meaningful(&t).then_some(t)
        })
        .take(10)
        .collect();

    let banks = load_banks(&s).await?;
    if samples.is_empty() || banks.is_empty() {
        return Ok(Json(json!({ "language": lang, "matches": [] })));
    }
    let (vectors, _) = index_bank_lang(&s, &banks, lang).await?;
    let embs = llm::embed_many(&s.config, &s.http, &samples).await;
    let vecs: Vec<Vec<f32>> = embs.into_iter().flatten().collect();
    if vecs.is_empty() {
        return Ok(Json(json!({ "language": lang, "matches": [] })));
    }
    let centroid = global_bank::centroid(&vecs);
    let k = req.top_k.unwrap_or(3).clamp(1, 20);
    let matches = global_bank::rank(&centroid, &banks, &vectors, k);
    Ok(Json(json!({ "language": lang, "matches": matches })))
}

// ---------------------------------------------------------------------------
// Exams
// ---------------------------------------------------------------------------

async fn list_exams(
    State(s): State<AppState>,
    Query(q): Query<ListQuery>,
) -> AppResult<Json<Vec<ExamSummary>>> {
    let mut exams = {
        let conn = s.db().await;
        store::list_exams(&conn, q.archived).await?
    };
    if let Some(course) = q.course.filter(|c| !c.is_empty()) {
        exams.retain(|x| x.course.as_deref() == Some(course.as_str()));
    }
    Ok(Json(exams))
}

async fn create_exam(
    State(s): State<AppState>,
    Json(req): Json<CreateExam>,
) -> AppResult<Json<Exam>> {
    if req.input_columns.is_empty() || req.output_columns.is_empty() {
        return Err(AppError::BadRequest(
            "input_columns and output_columns are required".into(),
        ));
    }
    let raw_name = req.name.clone().unwrap_or_else(|| {
        let stem = std::path::Path::new(&req.exam_file)
            .file_stem()
            .and_then(|x| x.to_str())
            .unwrap_or("exam");
        format!("{stem}_{}", store::timestamp_compact())
    });

    let mut exam = Exam {
        name: store::sanitize_name(&raw_name),
        exam_file: req.exam_file,
        id_columns: if req.id_columns.is_empty() {
            vec!["_row_number".to_string()]
        } else {
            req.id_columns
        },
        input_columns: req.input_columns,
        output_columns: req.output_columns.clone(),
        course: req.course.filter(|c| !c.is_empty()),
        last_updated: store::now_iso(),
        questions: HashMap::new(),
        scheme: None,
    };
    for col in &req.output_columns {
        exam.ensure_question(col);
    }
    // Seed grades already present in the sheet (auto-scored questions) so they
    // are not re-graded by hand. Read the file before taking the DB lock.
    let prefilled = exam_data(&s.config, &exam).map(|(rows, _)| rows).unwrap_or_default();
    {
        let conn = s.db().await;
        store::insert_exam(&conn, &exam).await?;
        // Every exam starts with a default grading session.
        store::create_session(&conn, &exam.name, DEFAULT_SESSION).await?;
        store::seed_prefilled_grades(&conn, &exam, &prefilled, &exam.output_columns).await?;
        if let Some(link) = &req.daisy_link {
            store::set_daisy_link(&conn, &exam.name, Some(link)).await?;
        }
    }
    let conn = s.db().await;
    Ok(Json(store::load_exam(&conn, &exam.name).await?.unwrap_or(exam)))
}

async fn get_exam(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<Json<Exam>> {
    let mut exam = load_exam_or_404(&s, &name).await?;
    // Surface the suggested scheme var on every question so the clients render it
    // without re-deriving the heuristic. In-memory only; persisted when the user
    // saves the config.
    for col in exam.output_columns.clone() {
        let q = exam.ensure_question(&col);
        if q.var.is_empty() {
            q.var = detect::default_var(&col);
        }
    }
    Ok(Json(exam))
}

async fn update_exam(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Json(req): Json<ExamMeta>,
) -> AppResult<Json<Exam>> {
    let conn = s.db().await;
    if !store::exam_exists(&conn, &name).await? {
        return Err(AppError::NotFound(format!("exam '{name}' not found")));
    }
    if let Some(course) = req.course {
        let course = if course.is_empty() { None } else { Some(course) };
        store::set_course(&conn, &name, course.as_deref()).await?;
    }
    store::touch(&conn, &name).await?;
    store::load_exam(&conn, &name)
        .await?
        .map(Json)
        .ok_or_else(|| AppError::NotFound(format!("exam '{name}' not found")))
}

async fn delete_exam(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<StatusCode> {
    let conn = s.db().await;
    if store::delete_exam(&conn, &name).await? {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(AppError::NotFound(format!("exam '{name}' not found")))
    }
}

async fn archive_exam(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<StatusCode> {
    let conn = s.db().await;
    if store::set_archived(&conn, &name, true).await? {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(AppError::NotFound(format!("exam '{name}' not found")))
    }
}

async fn unarchive_exam(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<StatusCode> {
    let conn = s.db().await;
    if store::set_archived(&conn, &name, false).await? {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(AppError::NotFound(format!("exam '{name}' not found")))
    }
}

#[derive(Deserialize)]
struct ColumnsReq {
    #[serde(default)]
    id_columns: Vec<String>,
    input_columns: Vec<String>,
    output_columns: Vec<String>,
}

/// Replace an exam's column mapping. Adds a question for each new output column
/// (index-paired with its input); existing questions and their grades are kept.
/// Used to expand a partially-configured exam to all its question columns.
async fn update_exam_columns(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Json(req): Json<ColumnsReq>,
) -> AppResult<Json<Exam>> {
    if req.input_columns.is_empty() || req.output_columns.is_empty() {
        return Err(AppError::BadRequest(
            "input_columns and output_columns are required".into(),
        ));
    }
    let mut exam = load_exam_or_404(&s, &name).await?;
    // Columns that already had a question keep their grades; only newly-added
    // ones get seeded from the sheet below.
    let existing: std::collections::HashSet<String> = exam.questions.keys().cloned().collect();
    exam.id_columns = if req.id_columns.is_empty() {
        vec!["_row_number".to_string()]
    } else {
        req.id_columns
    };
    exam.input_columns = req.input_columns;
    exam.output_columns = req.output_columns.clone();
    for col in &req.output_columns {
        exam.ensure_question(col);
    }
    let new_cols: Vec<String> = req
        .output_columns
        .iter()
        .filter(|c| !existing.contains(*c))
        .cloned()
        .collect();
    let prefilled = exam_data(&s.config, &exam).map(|(rows, _)| rows).unwrap_or_default();
    {
        let conn = s.db().await;
        store::set_columns(
            &conn,
            &name,
            &exam.id_columns,
            &exam.input_columns,
            &exam.output_columns,
        )
        .await?;
        for col in &req.output_columns {
            if let Some(q) = exam.questions.get(col) {
                store::upsert_question_row(&conn, &name, col, q).await?;
            }
        }
        store::seed_prefilled_grades(&conn, &exam, &prefilled, &new_cols).await?;
        store::touch(&conn, &name).await?;
    }
    Ok(Json(load_exam_or_404(&s, &name).await?))
}

// ---------------------------------------------------------------------------
// Sessions (lightweight grading passes under an exam)
// ---------------------------------------------------------------------------

async fn list_sessions(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<Json<Vec<SessionSummary>>> {
    let conn = s.db().await;
    if !store::exam_exists(&conn, &name).await? {
        return Err(AppError::NotFound(format!("exam '{name}' not found")));
    }
    Ok(Json(store::list_sessions(&conn, &name).await?))
}

async fn create_session(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Json(req): Json<CreateSessionReq>,
) -> AppResult<Json<Session>> {
    let conn = s.db().await;
    if !store::exam_exists(&conn, &name).await? {
        return Err(AppError::NotFound(format!("exam '{name}' not found")));
    }
    let raw = req
        .name
        .filter(|n| !n.trim().is_empty())
        .unwrap_or_else(|| format!("session_{}", store::timestamp_compact()));
    let session_name = store::sanitize_name(&raw);
    Ok(Json(store::create_session(&conn, &name, &session_name).await?))
}

async fn delete_session(
    State(s): State<AppState>,
    Path((name, session)): Path<(String, String)>,
) -> AppResult<StatusCode> {
    if session == DEFAULT_SESSION {
        return Err(AppError::BadRequest(
            "the default session cannot be deleted".into(),
        ));
    }
    let conn = s.db().await;
    if store::delete_session(&conn, &name, &session).await? {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(AppError::NotFound(format!("session '{session}' not found")))
    }
}

// ---------------------------------------------------------------------------
// Questions & grading
// ---------------------------------------------------------------------------

async fn put_question(
    State(s): State<AppState>,
    Path((name, col)): Path<(String, String)>,
    Json(req): Json<QuestionMeta>,
) -> AppResult<Json<QuestionGrades>> {
    // Hold the lock across load-modify-write so a concurrent metadata edit to the
    // same question can't clobber this one (lost update). Pure DB work, no I/O.
    let conn = s.db().await;
    let mut exam = store::load_exam(&conn, &name)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("exam '{name}' not found")))?;
    {
        let q = exam.ensure_question(&col);
        if let Some(x) = req.exam_question {
            q.exam_question = x;
        }
        if let Some(x) = req.sample_answer {
            q.sample_answer = x;
        }
        if let Some(x) = req.global_question_id {
            q.global_question_id = if x.is_empty() { None } else { Some(x) };
        }
    }
    let q = exam.questions.get(&col).cloned().ok_or_else(|| no_question(&col))?;
    store::transaction(&conn, async {
        store::upsert_question_row(&conn, &name, &col, &q).await?;
        // Linking to a global question id makes prior grades sharable as ICL examples.
        store::sync_question_grades_to_pool(&conn, &name, &col).await?;
        store::touch(&conn, &name).await?;
        Ok::<_, AppError>(())
    })
    .await?;
    store::load_question(&conn, &name, &col)
        .await?
        .map(Json)
        .ok_or_else(|| no_question(&col))
}

async fn run_sampling(
    State(s): State<AppState>,
    Path((name, col)): Path<(String, String)>,
    Json(req): Json<SamplingReq>,
) -> AppResult<Json<crate::domain::SamplingResult>> {
    let mut exam = load_exam_or_404(&s, &name).await?;
    exam.ensure_question(&col);
    let input_column = exam.questions[&col].input_column.clone();
    let id_columns = exam.id_columns.clone();
    let (rows, _) = exam_data(&s.config, &exam)?;

    let candidates: Vec<(String, String)> = rows
        .iter()
        .filter_map(|row| {
            let rid = domain::row_id(row, &id_columns);
            let text = row.get(&input_column).cloned().unwrap_or_default();
            domain::is_meaningful(&text).then_some((rid, text))
        })
        .collect();
    let n = req.n_samples.unwrap_or(NUM_REPRESENTATIVE_SAMPLES);

    let selected = match req.algorithm {
        Algorithm::Random => {
            let ids: Vec<String> = candidates.iter().map(|(rid, _)| rid.clone()).collect();
            sampling::random_sample(&ids, n)
        }
        Algorithm::Maximin => {
            let existing: std::collections::HashSet<String> = {
                let conn = s.db().await;
                store::load_feature_cache(&conn, &name, &input_column).await?
            }
            .into_keys()
            .collect();
            let to_embed: Vec<(String, String)> = candidates
                .iter()
                .filter(|(rid, _)| !existing.contains(rid))
                .cloned()
                .collect();
            if !to_embed.is_empty() {
                let texts: Vec<String> = to_embed.iter().map(|(_, t)| t.clone()).collect();
                let embs = llm::embed_many(&s.config, &s.http, &texts).await;
                let conn = s.db().await;
                for ((rid, _), emb) in to_embed.iter().zip(embs) {
                    if let Some(v) = emb {
                        store::put_feature_vector(&conn, &name, &input_column, rid, &v).await?;
                    }
                }
            }
            let cache = {
                let conn = s.db().await;
                store::load_feature_cache(&conn, &name, &input_column).await?
            };
            let valid: Vec<(String, Vec<f32>)> = candidates
                .iter()
                .filter_map(|(rid, _)| {
                    cache
                        .get(rid)
                        .filter(|v| !v.is_empty())
                        .map(|v| (rid.clone(), v.clone()))
                })
                .collect();
            sampling::maximin_sample(&valid, n)
        }
    };

    let result = crate::domain::SamplingResult {
        algorithm: req.algorithm.as_str().to_string(),
        selected_ids: selected.clone(),
        quality_score: 0.0,
        num_samples: selected.len(),
        timestamp: store::now_iso(),
    };
    {
        let q = exam.ensure_question(&col);
        q.sampling_result = Some(result.clone());
    }
    let q = exam.questions.get(&col).cloned().ok_or_else(|| no_question(&col))?;
    let conn = s.db().await;
    store::upsert_question_row(&conn, &name, &col, &q).await?;
    store::touch(&conn, &name).await?;
    Ok(Json(result))
}

async fn grade_item(
    State(s): State<AppState>,
    Path((name, col)): Path<(String, String)>,
    Json(req): Json<GradeReq>,
) -> AppResult<Json<QuestionGrades>> {
    validate_grade(&req.grade).map_err(AppError::BadRequest)?;
    let mut exam = load_exam_or_404(&s, &name).await?;
    exam.ensure_question(&col);
    let input_column = exam.questions[&col].input_column.clone();
    let id_columns = exam.id_columns.clone();
    let session = req
        .session
        .as_deref()
        .filter(|x| !x.trim().is_empty())
        .unwrap_or(DEFAULT_SESSION)
        .to_string();

    let (rows, _) = exam_data(&s.config, &exam)?;
    let input_text = rows
        .iter()
        .find(|r| domain::row_id(r, &id_columns) == req.row_id)
        .and_then(|r| r.get(&input_column).cloned())
        .unwrap_or_default();

    // Persist the question row first so the pool sync can read its global id.
    let q = exam.questions.get(&col).cloned().ok_or_else(|| no_question(&col))?;
    {
        let conn = s.db().await;
        store::upsert_question_row(&conn, &name, &col, &q).await?;
        store::create_session(&conn, &name, &session).await?;
    }

    // Cache a feature vector so the row can participate in future sampling.
    if domain::is_meaningful(&input_text) {
        let cached = {
            let conn = s.db().await;
            store::has_feature_vector(&conn, &name, &input_column, &req.row_id).await?
        };
        if !cached {
            if let Ok(v) = llm::embed(&s.config, &s.http, &input_text).await {
                let conn = s.db().await;
                store::put_feature_vector(&conn, &name, &input_column, &req.row_id, &v).await?;
            }
        }
    }

    let item = GradedItem {
        row_id: req.row_id.clone(),
        input_text,
        grade: req.grade.clone(),
        timestamp: store::now_iso(),
    };
    let conn = s.db().await;
    store::put_graded_item(&conn, &name, &col, &item, "manual", &session).await?;
    store::touch_session(&conn, &name, &session).await?;
    store::touch(&conn, &name).await?;
    store::load_question(&conn, &name, &col)
        .await?
        .map(Json)
        .ok_or_else(|| no_question(&col))
}

async fn ungrade_item(
    State(s): State<AppState>,
    Path((name, col, row_id)): Path<(String, String, String)>,
) -> AppResult<Json<QuestionGrades>> {
    let conn = s.db().await;
    store::delete_graded_item(&conn, &name, &col, &row_id).await?;
    store::touch(&conn, &name).await?;
    store::load_question(&conn, &name, &col)
        .await?
        .map(Json)
        .ok_or_else(|| no_question(&col))
}

async fn suggest(
    State(s): State<AppState>,
    Path((name, col)): Path<(String, String)>,
    Json(req): Json<SuggestReq>,
) -> AppResult<Json<AIGradeSuggestion>> {
    let exam = load_exam_or_404(&s, &name).await?;
    let question = exam.questions.get(&col).ok_or_else(|| no_question(&col))?;
    if !llm::has_enough_icl(question) {
        return Err(AppError::BadRequest(format!(
            "AI suggestions need at least {} graded examples for this question",
            llm::MIN_ICL_EXAMPLES
        )));
    }

    let id_columns = exam.id_columns.clone();
    let input_column = question.input_column.clone();
    let (rows, _) = exam_data(&s.config, &exam)?;
    let response_text = rows
        .iter()
        .find(|r| domain::row_id(r, &id_columns) == req.row_id)
        .and_then(|r| r.get(&input_column).cloned())
        .ok_or_else(|| AppError::NotFound(format!("row '{}' not found", req.row_id)))?;

    let suggestion = llm::suggest_grade(&s.config, &s.http, question, &response_text).await?;
    Ok(Json(suggestion))
}

async fn question_status(
    State(s): State<AppState>,
    Path((name, col)): Path<(String, String)>,
) -> AppResult<Json<Value>> {
    let exam = load_exam_or_404(&s, &name).await?;
    let q = exam.questions.get(&col).ok_or_else(|| no_question(&col))?;
    let external = q
        .external_graded_items
        .iter()
        .filter(|i| domain::is_meaningful(&i.input_text))
        .count();
    Ok(Json(json!({
        "graded": q.graded_items.len(),
        "valid_graded": q.valid_graded_count(),
        "external": external,
        "icl_ready": llm::has_enough_icl(q),
        "min_icl_examples": llm::MIN_ICL_EXAMPLES,
        "sampling_result": q.sampling_result,
    })))
}

async fn export(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<Response> {
    let exam = load_exam_or_404(&s, &name).await?;
    let (rows, cols) = exam_data(&s.config, &exam)?;
    let exam = seed_and_reload(&s, &exam, &rows).await?;
    let (filename, bytes) = store::build_graded_xlsx(&exam, &rows, &cols)?;
    Ok(download(&filename, XLSX_MIME, bytes))
}

// ---------------------------------------------------------------------------
// Examination scheme, question config & computed results
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct QuestionConfigUpdate {
    col: String,
    #[serde(default)]
    var: String,
    #[serde(default)]
    group: String,
    #[serde(default)]
    qtype: String,
    #[serde(default)]
    max_points: f64,
    #[serde(default)]
    position: i32,
    #[serde(default)]
    estimate: Option<String>,
}

#[derive(Serialize)]
struct ResultsResponse {
    results: Vec<StudentResult>,
    distribution: HashMap<String, usize>,
    stats: Option<scheme::GradeStats>,
    total_students: usize,
    complete: usize,
    has_scheme: bool,
    unresolved_conflicts: usize,
}

fn compute_results(
    exam: &Exam,
    rows: &[HashMap<String, String>],
    scheme: &GradeScheme,
) -> ResultsResponse {
    let questions = exam.scheme_questions();

    let mut results = Vec::with_capacity(rows.len());
    for row in rows {
        let rid = domain::row_id(row, &exam.id_columns);
        let points = exam.student_points(&rid);
        results.push(scheme::compute_student(&rid, scheme, &questions, &points));
    }

    let distribution = scheme::distribution(&results);
    let stats = scheme::stats(&results);
    let complete = results.iter().filter(|r| r.complete).count();
    let total_students = results.len();
    ResultsResponse {
        results,
        distribution,
        stats,
        total_students,
        complete,
        has_scheme: true,
        unresolved_conflicts: 0,
    }
}

/// Effective scheme variables for an exam's questions (in column order).
fn exam_question_vars(exam: &Exam) -> Vec<String> {
    exam.output_columns
        .iter()
        .filter_map(|c| exam.questions.get(c).map(|q| q.effective_var(c)))
        .collect()
}

async fn put_scheme(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Json(scheme): Json<GradeScheme>,
) -> AppResult<StatusCode> {
    let exam = load_exam_or_404(&s, &name).await?;
    scheme::validate_scheme(&scheme, &exam_question_vars(&exam))
        .map_err(AppError::BadRequest)?;
    let conn = s.db().await;
    store::set_scheme(&conn, &name, &Some(scheme)).await?;
    store::touch(&conn, &name).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn put_questions_config(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Json(updates): Json<Vec<QuestionConfigUpdate>>,
) -> AppResult<Json<Exam>> {
    // Hold the lock across load-modify-write (pure DB, no I/O) and write all
    // question rows in one transaction so the config update is atomic.
    let conn = s.db().await;
    let mut exam = store::load_exam(&conn, &name)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("exam '{name}' not found")))?;
    for u in &updates {
        let q = exam.ensure_question(&u.col);
        q.var = u.var.clone();
        q.group = u.group.clone();
        q.qtype = u.qtype.clone();
        q.max_points = u.max_points;
        q.position = u.position;
        q.estimate = u.estimate.clone().filter(|e| !e.is_empty());
    }
    // Each question must contribute a unique scheme variable, else points from
    // colliding questions would silently merge during compute.
    let mut seen = std::collections::HashSet::new();
    for col in &exam.output_columns {
        if let Some(q) = exam.questions.get(col) {
            let v = q.effective_var(col);
            if !seen.insert(v.clone()) {
                return Err(AppError::BadRequest(format!(
                    "duplicate scheme variable `{v}` - each question needs a unique var"
                )));
            }
        }
    }
    store::transaction(&conn, async {
        for u in &updates {
            let qc = exam
                .questions
                .get(&u.col)
                .cloned()
                .ok_or_else(|| no_question(&u.col))?;
            store::upsert_question_row(&conn, &name, &u.col, &qc).await?;
        }
        store::touch(&conn, &name).await?;
        Ok::<_, AppError>(())
    })
    .await?;
    store::load_exam(&conn, &name)
        .await?
        .map(Json)
        .ok_or_else(|| AppError::NotFound(format!("exam '{name}' not found")))
}

async fn get_results(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<Json<ResultsResponse>> {
    let exam = load_exam_or_404(&s, &name).await?;
    let (rows, _) = exam_data(&s.config, &exam)?;
    // Seed any grades from prefilled spreadsheet values not yet in the DB.
    // `put_graded_item` is an upsert, so this is safe to run every time.
    {
        let conn = s.db().await;
        store::seed_prefilled_grades(&conn, &exam, &rows, &exam.output_columns).await?;
    }
    // Reload to pick up newly seeded grades.
    let exam = load_exam_or_404(&s, &name).await?;
    let mut resp = match &exam.scheme {
        Some(scheme) => compute_results(&exam, &rows, scheme),
        None => ResultsResponse {
            results: Vec::new(),
            distribution: HashMap::new(),
            stats: None,
            total_students: rows.len(),
            complete: 0,
            has_scheme: false,
            unresolved_conflicts: 0,
        },
    };
    let conn = s.db().await;
    resp.unresolved_conflicts = store::count_conflicts(&conn, &name).await?;
    Ok(Json(resp))
}

async fn preview_results(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Json(scheme): Json<GradeScheme>,
) -> AppResult<Json<ResultsResponse>> {
    let exam = load_exam_or_404(&s, &name).await?;
    scheme::validate_scheme(&scheme, &exam_question_vars(&exam))
        .map_err(AppError::BadRequest)?;
    let (rows, _) = exam_data(&s.config, &exam)?;
    Ok(Json(compute_results(&exam, &rows, &scheme)))
}

// ---------------------------------------------------------------------------
// Import & merge graded sheets
// ---------------------------------------------------------------------------

#[derive(Clone, Deserialize, Serialize)]
struct ColMapping {
    column: String,
    output_col: String,
}

/// `id_column` and `mappings` may be left empty for a sheet carrying the
/// tentanator state column: the row id and question columns come from it.
#[derive(Deserialize)]
struct ImportReq {
    file: String,
    #[serde(default)]
    id_column: String,
    #[serde(default)]
    mappings: Vec<ColMapping>,
    #[serde(default)]
    label: Option<String>,
}

impl ImportReq {
    /// Grade source recorded for cells this import writes or contests.
    fn source(&self) -> String {
        format!("imported:{}", self.label.as_deref().unwrap_or(&self.file))
    }
}

#[derive(Deserialize)]
struct ResolveReq {
    output_col: String,
    row_id: String,
    choose: String, // "existing" | "incoming"
}

#[derive(Serialize)]
struct ConflictSample {
    output_col: String,
    row_id: String,
    existing: String,
    incoming: String,
}

#[derive(Default, Serialize)]
struct ImportSummary {
    new: usize,
    /// Edited in the sheet over a stored grade unchanged since export.
    updated: usize,
    same: usize,
    conflict: usize,
    skipped: usize,
    unknown_ids: usize,
    conflicts: Vec<ConflictSample>,
    /// The sheet carries the export state column (three-way merge).
    snapshot: bool,
    /// Mappings used (the auto-detected ones when the request had none).
    mappings: Vec<ColMapping>,
}

/// Read-only plan of a grade import: the summary plus the grades to write and
/// the conflicts to queue. With the export state column, a cell untouched in
/// the sheet is never a conflict and one edited over an unmoved stored grade
/// overwrites it; see `snapshot::merge`.
type ImportPlan = (ImportSummary, Vec<(String, GradedItem)>, Vec<domain::GradeConflict>);

/// Rows of an import sheet in the exams directory.
fn import_rows(s: &AppState, req: &ImportReq) -> AppResult<Vec<HashMap<String, String>>> {
    let ipath = store::resolve_exam_path(&s.config, &req.file)
        .ok_or_else(|| AppError::NotFound(format!("import file '{}' not found", req.file)))?;
    store::read_exam_data(&ipath)
}

async fn plan_grade_import(
    s: &AppState,
    conn: &turso::Connection,
    exam: &Exam,
    req: &ImportReq,
    irows: &[HashMap<String, String>],
) -> AppResult<ImportPlan> {
    let (roster, _) = exam_data(&s.config, exam)?;
    let roster_by_id: HashMap<String, &HashMap<String, String>> = roster
        .iter()
        .map(|r| (domain::row_id(r, &exam.id_columns), r))
        .collect();
    let label = req.source();

    let mut summary = ImportSummary {
        snapshot: snapshot::sheet_has_state(irows, &exam.name),
        mappings: req.mappings.clone(),
        ..Default::default()
    };
    if summary.mappings.is_empty() && summary.snapshot {
        let headers = irows.first();
        summary.mappings = exam
            .output_columns
            .iter()
            .filter(|c| headers.is_some_and(|h| h.contains_key(*c)))
            .map(|c| ColMapping { column: c.clone(), output_col: c.clone() })
            .collect();
    }

    let mut writes = Vec::new();
    let mut conflicts = Vec::new();
    for irow in irows {
        let state = snapshot::RowState::of_row(irow, &exam.name);
        let id = if req.id_column.is_empty() {
            state.as_ref().map(|st| st.id.clone()).unwrap_or_default()
        } else {
            irow.get(&req.id_column).cloned().unwrap_or_default()
        };
        if id.is_empty() {
            continue;
        }
        let Some(student) = roster_by_id.get(&id) else {
            summary.unknown_ids += 1;
            continue;
        };
        for m in &summary.mappings {
            let incoming = irow.get(&m.column).cloned().unwrap_or_default();
            if !domain::is_meaningful(&incoming) {
                summary.skipped += 1;
                continue;
            }
            let existing = store::get_graded(conn, &exam.name, &m.output_col, &id).await?;
            let current = existing.as_ref().map(|(g, _)| g.as_str()).unwrap_or("");
            let base = state.as_ref().and_then(|st| st.base(&m.column));
            let input_text = exam
                .questions
                .get(&m.output_col)
                .and_then(|q| student.get(&q.input_column))
                .cloned()
                .unwrap_or_default();
            match snapshot::merge(base, current, &incoming) {
                Merge::Same => summary.same += 1,
                Merge::New | Merge::Update => {
                    if existing.is_some() {
                        summary.updated += 1;
                    } else {
                        summary.new += 1;
                    }
                    writes.push((
                        m.output_col.clone(),
                        GradedItem {
                            row_id: id.clone(),
                            input_text,
                            grade: incoming,
                            timestamp: store::now_iso(),
                        },
                    ));
                }
                Merge::Conflict => {
                    let (existing_grade, existing_source) = existing.unwrap_or_default();
                    summary.conflict += 1;
                    if summary.conflicts.len() < 100 {
                        summary.conflicts.push(ConflictSample {
                            output_col: m.output_col.clone(),
                            row_id: id.clone(),
                            existing: existing_grade.clone(),
                            incoming: incoming.clone(),
                        });
                    }
                    conflicts.push(domain::GradeConflict {
                        output_col: m.output_col.clone(),
                        row_id: id.clone(),
                        existing_grade,
                        existing_source,
                        incoming_grade: incoming,
                        incoming_source: label.clone(),
                        input_text,
                        timestamp: store::now_iso(),
                    });
                }
            }
        }
    }
    Ok((summary, writes, conflicts))
}

/// Preview an import. With no mappings and no state column this returns an
/// empty summary (`snapshot: false`), telling the client to ask for a mapping.
async fn import_preview(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Json(req): Json<ImportReq>,
) -> AppResult<Json<ImportSummary>> {
    let conn = s.db().await;
    let exam = store::load_exam(&conn, &name)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("exam '{name}' not found")))?;
    let irows = import_rows(&s, &req)?;
    let (summary, _, _) = plan_grade_import(&s, &conn, &exam, &req, &irows).await?;
    Ok(Json(summary))
}

async fn import_apply(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Json(req): Json<ImportReq>,
) -> AppResult<Json<ImportSummary>> {
    let conn = s.db().await;
    let exam = store::load_exam(&conn, &name)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("exam '{name}' not found")))?;
    let irows = import_rows(&s, &req)?;
    let summary = apply_grade_import(&s, &conn, &exam, &req, &irows).await?.0;
    Ok(Json(summary))
}

/// Plan and write an import in one transaction: a mid-loop failure rolls back
/// rather than leaving a half-applied import. Conflicts are queued for review.
async fn apply_grade_import(
    s: &AppState,
    conn: &turso::Connection,
    exam: &Exam,
    req: &ImportReq,
    irows: &[HashMap<String, String>],
) -> AppResult<ImportPlan> {
    let label = req.source();
    let name = &exam.name;
    store::transaction(conn, async {
        let plan = plan_grade_import(s, conn, exam, req, irows).await?;
        if plan.0.mappings.is_empty() {
            return Err(AppError::BadRequest(
                "no columns mapped (the sheet has no tentanator state column)".into(),
            ));
        }
        write_planned(conn, name, &label, &plan.1, &plan.2).await?;
        Ok::<_, AppError>(plan)
    })
    .await
}

/// Write planned grades and queue conflicts (inside the caller's transaction).
async fn write_planned(
    conn: &turso::Connection,
    name: &str,
    label: &str,
    writes: &[(String, GradedItem)],
    conflicts: &[domain::GradeConflict],
) -> AppResult<()> {
    for (col, item) in writes {
        store::put_graded_item(conn, name, col, item, label, "").await?;
    }
    for c in conflicts {
        store::add_conflict(conn, name, c).await?;
    }
    store::touch(conn, name).await
}

async fn export_daisy_route(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<Response> {
    let exam = load_exam_or_404(&s, &name).await?;
    let (rows, _) = exam_data(&s.config, &exam)?;
    let exam = seed_and_reload(&s, &exam, &rows).await?;
    let scheme = exam
        .scheme
        .as_ref()
        .ok_or_else(|| AppError::BadRequest("no grade scheme configured".into()))?;
    let resp = compute_results(&exam, &rows, scheme);
    // The sheet is for Daisy's grade import: never hand it out half-graded.
    let incomplete = resp.total_students - resp.complete;
    if incomplete > 0 {
        return Err(AppError::Conflict(format!(
            "{incomplete} student(s) still have questions that need grading"
        )));
    }
    let (filename, bytes) = store::build_daisy_xlsx(&exam, &resp.results)?;
    Ok(download(&filename, XLSX_MIME, bytes))
}

async fn export_csv_route(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<Response> {
    let exam = load_exam_or_404(&s, &name).await?;
    let (rows, _) = exam_data(&s.config, &exam)?;
    let exam = seed_and_reload(&s, &exam, &rows).await?;
    let results = exam
        .scheme
        .as_ref()
        .map(|sc| compute_results(&exam, &rows, sc).results)
        .unwrap_or_default();
    let (filename, bytes) = store::build_per_question_csv(&exam, &rows, &results)?;
    Ok(download(&filename, "text/csv; charset=utf-8", bytes))
}

/// Stream a previously-produced file from `graded_exams/` (e.g. the results PDF).
async fn download_graded(
    State(s): State<AppState>,
    Path(filename): Path<String>,
) -> AppResult<Response> {
    let fname = std::path::Path::new(&filename)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .ok_or_else(|| AppError::BadRequest("invalid filename".into()))?;
    let path = s.config.graded_dir().join(fname);
    let bytes = std::fs::read(&path)
        .map_err(|_| AppError::NotFound(format!("file '{fname}' not found")))?;
    let ct = if fname.ends_with(".pdf") {
        "application/pdf"
    } else if fname.ends_with(".csv") {
        "text/csv; charset=utf-8"
    } else if fname.ends_with(".xlsx") {
        XLSX_MIME
    } else {
        "application/octet-stream"
    };
    Ok(download(fname, ct, bytes))
}

// ---------------------------------------------------------------------------
// Results-PDF render data + trigger
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct RenderQuestion {
    label: String,
    group: String,
    qtype: String,
    response: String,
    points: Option<f64>,
    max: f64,
    estimated: bool,
}
#[derive(Serialize)]
struct RenderStudent {
    id: String,
    grade: String,
    rounded_from: Option<String>,
    total: f64,
    questions: Vec<RenderQuestion>,
}
#[derive(Serialize)]
struct RenderData {
    exam: String,
    students: Vec<RenderStudent>,
}
#[derive(Deserialize)]
struct ResultsPdfReq {
    #[serde(default)]
    scanned_pdf: Option<String>,
}

async fn render_data(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<Json<RenderData>> {
    let exam = load_exam_or_404(&s, &name).await?;
    let (rows, _) = exam_data(&s.config, &exam)?;
    let scheme = exam.scheme.clone().unwrap_or_default();
    let questions = exam.scheme_questions();

    let mut students = Vec::new();
    for row in &rows {
        let rid = domain::row_id(row, &exam.id_columns);
        let points = exam.student_points(&rid);
        let sr = scheme::compute_student(&rid, &scheme, &questions, &points);
        let est: std::collections::HashSet<&str> = sr.estimated.iter().map(|s| s.as_str()).collect();

        let mut rq = Vec::new();
        for (col, q) in exam.configured_questions() {
            rq.push(RenderQuestion {
                label: q.label(col),
                group: q.group.clone(),
                qtype: q.qtype.clone(),
                response: row.get(&q.input_column).cloned().unwrap_or_default(),
                points: q.points_for(&rid),
                max: q.max_points,
                estimated: est.contains(q.effective_var(col).as_str()),
            });
        }
        students.push(RenderStudent {
            id: rid,
            grade: sr.grade,
            rounded_from: sr.rounded_from,
            total: sr.total,
            questions: rq,
        });
    }
    Ok(Json(RenderData { exam: name, students }))
}

// ---------------------------------------------------------------------------
// Second pass (students close to a better grade)
// ---------------------------------------------------------------------------

/// Default distance to a better grade that counts as borderline.
const DEFAULT_MARGIN: f64 = 1.0;

#[derive(Deserialize)]
struct MarginQuery {
    #[serde(default)]
    margin: Option<f64>,
}

impl MarginQuery {
    fn margin(&self) -> AppResult<f64> {
        let m = self.margin.unwrap_or(DEFAULT_MARGIN);
        if m.is_finite() && m > 0.0 {
            Ok(m)
        } else {
            Err(AppError::BadRequest("margin must be a positive number".into()))
        }
    }
}

#[derive(Deserialize)]
struct SecondPassImportReq {
    file: String,
    #[serde(default)]
    dry_run: bool,
}

/// Exam (with prefilled grades seeded) and its roster rows.
async fn graded_exam(
    s: &AppState,
    name: &str,
) -> AppResult<(Exam, Vec<HashMap<String, String>>)> {
    let exam = load_exam_or_404(s, name).await?;
    let (rows, _) = exam_data(&s.config, &exam)?;
    let exam = seed_and_reload(s, &exam, &rows).await?;
    Ok((exam, rows))
}

async fn second_pass_report(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Query(q): Query<MarginQuery>,
) -> AppResult<Json<second_pass::SecondPassReport>> {
    let margin = q.margin()?;
    let (exam, rows) = graded_exam(&s, &name).await?;
    Ok(Json(second_pass::report(&exam, &rows, margin)))
}

async fn export_second_pass(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Json(q): Json<MarginQuery>,
) -> AppResult<Response> {
    let margin = q.margin()?;
    let (exam, rows) = graded_exam(&s, &name).await?;
    let rep = second_pass::report(&exam, &rows, margin);
    let (filename, bytes) = second_pass::build_sheet(&exam, &rows, &rep)?;
    Ok(download(&filename, XLSX_MIME, bytes))
}

/// Import a filled review sheet. The reviewer is authoritative: changed points
/// overwrite the stored grade (source `second-pass`), unless the sheet's state
/// column shows the stored points also moved since export (queued as conflicts).
async fn second_pass_import(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Json(req): Json<SecondPassImportReq>,
) -> AppResult<Json<second_pass::SecondPassImport>> {
    let (exam, rows) = graded_exam(&s, &name).await?;
    let path = store::resolve_exam_path(&s.config, &req.file)
        .ok_or_else(|| AppError::NotFound(format!("file '{}' not found", req.file)))?;
    let sheet = store::read_exam_data(&path)?;
    let (mut summary, writes, conflicts) = second_pass::plan_import(&exam, &rows, &sheet)?;
    if req.dry_run || (writes.is_empty() && conflicts.is_empty()) {
        return Ok(Json(summary));
    }
    let conn = s.db().await;
    store::transaction(&conn, async {
        for (col, item) in &writes {
            store::put_graded_item(&conn, &name, col, item, second_pass::SOURCE, "").await?;
        }
        for (col, item) in conflicts {
            let (existing_grade, existing_source) =
                store::get_graded(&conn, &name, &col, &item.row_id).await?.unwrap_or_default();
            let conflict = domain::GradeConflict {
                output_col: col,
                row_id: item.row_id,
                existing_grade,
                existing_source,
                incoming_grade: item.grade,
                incoming_source: second_pass::SOURCE.to_string(),
                input_text: item.input_text,
                timestamp: item.timestamp,
            };
            store::add_conflict(&conn, &name, &conflict).await?;
        }
        store::touch(&conn, &name).await?;
        Ok::<_, AppError>(())
    })
    .await?;
    summary.applied = true;
    Ok(Json(summary))
}

/// Start a background results-PDF render (or return the one already running
/// for this exam). Returns immediately; poll `GET` for its status.
async fn export_results_pdf(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Json(req): Json<ResultsPdfReq>,
) -> AppResult<(StatusCode, Json<PdfJob>)> {
    if s.config.renderer_url.is_empty() {
        return Err(AppError::BadRequest(
            "results renderer not configured (set RENDERER_URL)".into(),
        ));
    }
    {
        let conn = s.db().await;
        if !store::exam_exists(&conn, &name).await? {
            return Err(AppError::NotFound(format!("exam '{name}' not found")));
        }
    }
    let job =
        pdf_jobs::start(&s.pdf_jobs, s.http.clone(), &s.config.renderer_url, &name, req.scanned_pdf)
            .await;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

/// The exam's latest results-PDF job, or `null` if none has run since startup.
async fn results_pdf_job(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> Json<Option<PdfJob>> {
    Json(pdf_jobs::get(&s.pdf_jobs, &name).await)
}

/// A scanned PDF reported alongside whether it is eligible to supply cover
/// pages for this exam: its decoded cover ids must equal the roster ids (equal
/// counts alone do not qualify). `covers` is None when the ids could not be
/// decoded (renderer disabled or decode failure).
#[derive(Serialize)]
struct ScanMatch {
    filename: String,
    covers: Option<usize>,
    needed: usize,
    matches: bool,
    missing_ids: Vec<String>,
    unexpected_ids: Vec<String>,
}

/// Roster ids of an exam (one per student row), as the renderer keys covers.
fn roster_ids(exam: &Exam, rows: &[HashMap<String, String>]) -> Vec<String> {
    rows.iter().map(|r| domain::row_id(r, &exam.id_columns)).collect()
}

/// List scanned PDFs with their decoded cover ids compared against this
/// exam's roster, flagging only exact matches as eligible for cover pages.
/// Waits for any decode not yet cached (slow on a first pass).
async fn list_exam_scans(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<Json<Vec<ScanMatch>>> {
    let exam = load_exam_or_404(&s, &name).await?;
    let (rows, _) = exam_data(&s.config, &exam)?;
    let roster = roster_ids(&exam, &rows);
    let needed = roster.len();
    let scans = store::list_pdf_files(&s.config);

    let results = futures::future::join_all(scans.into_iter().map(|filename| {
        let s = s.clone();
        let (roster, name) = (&roster, &name);
        async move {
            let path = store::resolve_scan_path(&s.config, &filename)
                .filter(|_| !s.config.renderer_url.is_empty());
            let mut ids = None;
            if let Some(path) = path {
                let fut =
                    covers::check(&s.cover_checks, &s.http, &s.config.renderer_url, &filename, &path)
                        .await;
                let _ = fut.clone().await;
                ids = covers::peek(&s.cover_checks, &filename, &path, &fut).await.and_then(Result::ok);
            }
            let Some(ids) = ids else {
                return ScanMatch {
                    filename,
                    covers: None,
                    needed,
                    matches: false,
                    missing_ids: Vec::new(),
                    unexpected_ids: Vec::new(),
                };
            };
            let st = covers::evaluate(name, &filename, roster, &ids);
            ScanMatch {
                filename,
                covers: st.cover_count.map(|c| c as usize),
                needed,
                matches: st.state == covers::CoverState::Ready,
                missing_ids: st.missing_ids,
                unexpected_ids: st.unexpected_ids,
            }
        }
    }))
    .await;
    Ok(Json(results))
}

/// Validation status of the exam's linked front-page scan. Never blocks on a
/// decode: while one runs the state is `checking` and clients poll.
async fn cover_status(s: &AppState, exam: &Exam) -> AppResult<CoverStatus> {
    let (rows, _) = exam_data(&s.config, exam)?;
    let roster = roster_ids(exam, &rows);
    let linked = {
        let conn = s.db().await;
        store::get_cover_scan(&conn, &exam.name).await?
    };
    let Some(scan) = linked else {
        return Ok(covers::pending(&exam.name, CoverState::Missing, None, &roster, None));
    };
    let Some(path) = store::resolve_scan_path(&s.config, &scan) else {
        return Ok(covers::pending(
            &exam.name,
            CoverState::Missing,
            Some(&scan),
            &roster,
            Some(format!("linked scan '{scan}' is no longer on disk")),
        ));
    };
    if s.config.renderer_url.is_empty() {
        return Ok(covers::pending(
            &exam.name,
            CoverState::Unavailable,
            Some(&scan),
            &roster,
            Some("results renderer is not configured; cover ids cannot be decoded".into()),
        ));
    }
    let fut = covers::check(&s.cover_checks, &s.http, &s.config.renderer_url, &scan, &path).await;
    let Some(decoded) = covers::peek(&s.cover_checks, &scan, &path, &fut).await else {
        return Ok(covers::pending(&exam.name, CoverState::Checking, Some(&scan), &roster, None));
    };
    Ok(decoded.map_or_else(
        |e| covers::pending(&exam.name, CoverState::Unavailable, Some(&scan), &roster, Some(e)),
        |ids| covers::evaluate(&exam.name, &scan, &roster, &ids),
    ))
}

async fn get_cover_scan(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<Json<CoverStatus>> {
    let exam = load_exam_or_404(&s, &name).await?;
    Ok(Json(cover_status(&s, &exam).await?))
}

#[derive(Deserialize)]
struct SetCoverScanReq {
    scanned_pdf: Option<String>,
}

/// Link (or with `null`, unlink) the exam's front-page scan and start
/// validating it. Returns the new status (usually `checking` at first).
async fn set_cover_scan(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Json(req): Json<SetCoverScanReq>,
) -> AppResult<Json<CoverStatus>> {
    let exam = load_exam_or_404(&s, &name).await?;
    let scan = req.scanned_pdf.filter(|f| !f.trim().is_empty());
    if let Some(f) = &scan {
        if store::resolve_scan_path(&s.config, f).is_none() {
            return Err(AppError::NotFound(format!("scanned PDF '{f}' not found")));
        }
    }
    {
        let conn = s.db().await;
        store::set_cover_scan(&conn, &name, scan.as_deref()).await?;
    }
    Ok(Json(cover_status(&s, &exam).await?))
}

// --- iExam/Daisy integration (dsv-bridge; read-only) --------------------------

async fn dsv_status(State(s): State<AppState>) -> Json<DsvStatus> {
    Json(dsv::status(&s.http, &s.config.dsv_bridge_url).await)
}

#[derive(Deserialize)]
struct SittingsQuery {
    momenttillf_id: u32,
}

/// Examination sittings of a Daisy course offering (read from Daisy).
async fn dsv_sittings(
    State(s): State<AppState>,
    Query(q): Query<SittingsQuery>,
) -> AppResult<Json<Vec<DaisySitting>>> {
    let query = [("momenttillf_id", q.momenttillf_id.to_string())];
    Ok(Json(dsv::get(&s.http, &s.config.dsv_bridge_url, "/daisy/sittings", &query).await?))
}

/// Quiz activities of an iExam course (read from iExam).
async fn dsv_iexam_quizzes(
    State(s): State<AppState>,
    Path(course_id): Path<u32>,
) -> AppResult<Json<Vec<IExamQuiz>>> {
    let path = format!("/iexam/courses/{course_id}/quizzes");
    Ok(Json(dsv::get(&s.http, &s.config.dsv_bridge_url, &path, &[]).await?))
}

#[derive(Deserialize)]
struct CoursesQuery {
    #[serde(default)]
    semester: Option<String>,
    code: String,
}

/// Daisy course offerings of a semester (default: the current one) whose code
/// matches.
async fn dsv_courses(
    State(s): State<AppState>,
    Query(q): Query<CoursesQuery>,
) -> AppResult<Json<Vec<dsv::DaisyCourse>>> {
    let semester = q
        .semester
        .filter(|x| !x.trim().is_empty())
        .unwrap_or_else(|| dsv::current_semester(chrono::Local::now().date_naive()));
    let query = [("semester", semester), ("code", q.code)];
    Ok(Json(dsv::get(&s.http, &s.config.dsv_bridge_url, "/daisy/courses", &query).await?))
}

/// Download a quiz's grades + responses reports from iExam (into
/// `exams_in_raw/`) and combine them into an exam sheet in `exams/`, the same
/// as uploading both Moodle files and running the combine. Given the Daisy
/// course and sitting, the sheet is named after the sitting and the exam's
/// name, course and Daisy link are suggested for creating it.
async fn dsv_iexam_fetch(
    State(s): State<AppState>,
    Json(req): Json<dsv::IExamFetchRequest>,
) -> AppResult<Json<IExamFetch>> {
    let names = req
        .course
        .as_ref()
        .zip(req.sitting.as_ref())
        .and_then(|(c, st)| dsv::sitting_names(&c.code, &c.semester, &st.title));
    let output = req.output_name.clone().or_else(|| names.as_ref().map(|n| n.1.clone()));
    let f = fetch_reports(&s, req.cmid).await?;
    let c = combine_files(&s.config, &f.grades_file, &f.responses_file, output.as_deref())?;
    Ok(Json(IExamFetch {
        grades_file: f.grades_file,
        responses_file: f.responses_file,
        filename: c.filename,
        students: c.students as u32,
        questions: c.questions as u32,
        dropped_columns: c.dropped_columns,
        suggested_name: names.map(|n| n.0),
        course: req.course.as_ref().map(|c| c.code.clone()),
        link: req.sitting.as_ref().map(|st| DaisyLink {
            momenttillf_id: st.momenttillf_id,
            examtillf_id: st.examtillf_id,
            iexam_course_id: st.iexam_course_id,
        }),
    }))
}

async fn fetch_reports(s: &AppState, cmid: u32) -> AppResult<dsv::FetchedReports> {
    dsv::post(&s.http, &s.config.dsv_bridge_url, "/iexam/reports", &json!({ "cmid": cmid })).await
}

/// Pull the points graded in iExam since the exam was created (e.g. a
/// colleague grading their questions there): a three-way merge per cell with
/// iExam as last read as the base (the exam's own sheet until the first pull).
/// Changed in iExam and untouched here is taken (an answer that needed grading
/// and is still ungraded here gets the points); changed on both sides
/// differently becomes an import conflict, so nothing done here is overwritten.
async fn iexam_points(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<Json<dsv::IExamPoints>> {
    let exam = load_exam_or_404(&s, &name).await?;
    let [id_column] = exam.id_columns.as_slice() else {
        return Err(AppError::BadRequest(
            "matching iExam rows needs an exam with exactly one ID column".into(),
        ));
    };
    let link = require_daisy_link(&s, &name).await?;
    let course = link.iexam_course_id.ok_or_else(|| {
        AppError::BadRequest("the linked Daisy sitting has no iExam course".into())
    })?;
    let path = format!("/iexam/courses/{course}/quizzes");
    let quizzes: Vec<IExamQuiz> = dsv::get(&s.http, &s.config.dsv_bridge_url, &path, &[]).await?;
    let [quiz] = quizzes.as_slice() else {
        return Err(AppError::BadRequest(format!(
            "iExam course {course} has {} quizzes; expected exactly one",
            quizzes.len()
        )));
    };
    let f = fetch_reports(&s, quiz.cmid).await?;
    let raw = |n: &str| s.config.raw_dir().join(n);
    let combined = moodle::combine(&raw(&f.grades_file), &raw(&f.responses_file))?;
    let at = store::now_iso();
    let dir = s.config.raw_dir().join("iexam_points");
    std::fs::create_dir_all(&dir)?;
    let file = format!(
        "{}_{}.xlsx",
        store::sanitize_name(&name),
        chrono::Local::now().format("%Y%m%d_%H%M%S_%3f")
    );
    store::write_xlsx(&dir.join(&file), &combined.headers, &combined.rows)?;
    let irows = store::read_exam_data(&dir.join(&file))?;

    let (roster, _) = exam_data(&s.config, &exam)?;
    let exam = seed_and_reload(&s, &exam, &roster).await?;
    let sheet: HashMap<String, &HashMap<String, String>> =
        roster.iter().map(|r| (domain::row_id(r, &exam.id_columns), r)).collect();
    let cols: Vec<&String> = exam
        .output_columns
        .iter()
        .filter(|c| irows.first().is_some_and(|h| h.contains_key(*c)))
        .collect();
    if cols.is_empty() {
        return Err(AppError::BadRequest("the iExam sheet has none of this exam's columns".into()));
    }
    let label = "imported:iExam";
    let conn = s.db().await;
    let (writes, conflicts) = store::transaction(&conn, async {
        let reads = store::get_iexam_reads(&conn, &name).await?;
        let mut writes = Vec::new();
        let mut conflicts = Vec::new();
        for irow in &irows {
            let id = irow.get(id_column).cloned().unwrap_or_default();
            let Some(student) = sheet.get(&id) else { continue };
            for col in &cols {
                let incoming = dsv::points_value(irow.get(*col).map_or("", String::as_str));
                let key = ((*col).clone(), id.clone());
                let base = reads.get(&key).cloned().unwrap_or_else(|| {
                    dsv::points_value(student.get(*col).map_or("", String::as_str))
                });
                if incoming != base {
                    store::set_iexam_read(&conn, &name, col, &id, &incoming).await?;
                }
                if incoming.is_empty() {
                    continue;
                }
                let existing = store::get_graded(&conn, &name, col, &id).await?;
                let current = existing.as_ref().map_or("", |(g, _)| g.as_str());
                let decision = snapshot::merge(Some(&base), current, &incoming);
                if decision == Merge::Same {
                    continue;
                }
                let input_text = exam
                    .questions
                    .get(*col)
                    .and_then(|q| student.get(&q.input_column))
                    .cloned()
                    .unwrap_or_default();
                if decision == Merge::Conflict {
                    let (existing_grade, existing_source) = existing.unwrap_or_default();
                    conflicts.push(domain::GradeConflict {
                        output_col: (*col).clone(),
                        row_id: id.clone(),
                        existing_grade,
                        existing_source,
                        incoming_grade: incoming,
                        incoming_source: label.into(),
                        input_text,
                        timestamp: at.clone(),
                    });
                } else {
                    let item =
                        GradedItem { row_id: id.clone(), input_text, grade: incoming, timestamp: at.clone() };
                    writes.push(((*col).clone(), item));
                }
            }
        }
        write_planned(&conn, &name, label, &writes, &conflicts).await?;
        store::set_iexam_pull(&conn, &name, &at).await?;
        Ok::<_, AppError>((writes, conflicts))
    })
    .await?;
    let exam = store::load_exam(&conn, &name)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("exam '{name}' not found")))?;
    drop(conn);
    let pulled = exam
        .output_columns
        .iter()
        .filter_map(|c| {
            let n = writes.iter().filter(|(col, _)| col == c).count();
            (n > 0).then(|| dsv::QuestionCount { label: c.clone(), students: n as u32 })
        })
        .collect();
    Ok(Json(dsv::IExamPoints {
        file,
        at,
        pulled,
        conflicts: conflicts.len() as u32,
        still_ungraded: ungraded_questions(&exam, &roster),
    }))
}

async fn get_daisy_link(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<Json<Option<DaisyLink>>> {
    load_exam_or_404(&s, &name).await?;
    let conn = s.db().await;
    Ok(Json(store::get_daisy_link(&conn, &name).await?))
}

/// Link the exam to a Daisy sitting (or with `null`, unlink it).
async fn set_daisy_link(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Json(link): Json<Option<DaisyLink>>,
) -> AppResult<Json<Option<DaisyLink>>> {
    load_exam_or_404(&s, &name).await?;
    let conn = s.db().await;
    store::set_daisy_link(&conn, &name, link.as_ref()).await?;
    Ok(Json(store::get_daisy_link(&conn, &name).await?))
}

async fn require_daisy_link(s: &AppState, name: &str) -> AppResult<DaisyLink> {
    let conn = s.db().await;
    store::get_daisy_link(&conn, name)
        .await?
        .ok_or_else(|| AppError::BadRequest("link a Daisy sitting to this exam first".into()))
}

/// Download the linked sitting's scanned exams PDF from Daisy into `scans/`
/// and link it as the exam's front-page scan, which starts its validation.
/// Daisy builds the PDF on request, so this always gets the current scan.
async fn daisy_fetch_scan(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<Json<CoverStatus>> {
    let exam = load_exam_or_404(&s, &name).await?;
    let link = require_daisy_link(&s, &name).await?;
    let filename = format!("daisy-{}-{}.pdf", link.examtillf_id, store::sanitize_name(&name));
    #[derive(Deserialize)]
    struct Saved {
        filename: String,
    }
    let saved: Saved = dsv::post(
        &s.http,
        &s.config.dsv_bridge_url,
        "/daisy/scan",
        &json!({
            "examtillf_id": link.examtillf_id,
            "momenttillf_id": link.momenttillf_id,
            "filename": filename,
        }),
    )
    .await?;
    {
        let conn = s.db().await;
        store::set_cover_scan(&conn, &name, Some(&saved.filename)).await?;
    }
    Ok(Json(cover_status(&s, &exam).await?))
}

/// Questions some students still have no grade for, with how many.
fn ungraded_questions(
    exam: &Exam,
    rows: &[HashMap<String, String>],
) -> Vec<dsv::QuestionCount> {
    let ids: Vec<String> = rows.iter().map(|r| domain::row_id(r, &exam.id_columns)).collect();
    exam.configured_questions()
        .filter_map(|(col, q)| {
            let n = ids.iter().filter(|id| q.points_for(id).is_none()).count();
            (n > 0).then(|| dsv::QuestionCount { label: col.clone(), students: n as u32 })
        })
        .collect()
}

/// Everything a Daisy submission decision rests on, recomputed from scratch:
/// the preview both clients show and the gate every submit passes.
struct DaisyState {
    preview: DaisyPreview,
    exam: Exam,
    results: Vec<StudentResult>,
}

async fn daisy_state(s: &AppState, name: &str) -> AppResult<DaisyState> {
    let exam = load_exam_or_404(s, name).await?;
    let (rows, _) = exam_data(&s.config, &exam)?;
    let exam = seed_and_reload(s, &exam, &rows).await?;
    let (link, linked_scan, conflicts, submissions, last_iexam_pull) = {
        let conn = s.db().await;
        (
            store::get_daisy_link(&conn, name).await?,
            store::get_cover_scan(&conn, name).await?,
            store::count_conflicts(&conn, name).await?,
            store::list_daisy_submissions(&conn, name).await?,
            store::get_iexam_pull(&conn, name).await?,
        )
    };
    let results = exam
        .scheme
        .as_ref()
        .map(|sc| compute_results(&exam, &rows, sc).results)
        .unwrap_or_default();
    let grade_rows = store::daisy_rows(&results);
    let ungraded = ungraded_questions(&exam, &rows);
    let incomplete = results.iter().filter(|r| !r.complete).count();
    let cover = cover_status(s, &exam).await?.state;
    let blockers = dsv::preview_blockers(&dsv::SubmitFacts {
        link: link.as_ref(),
        has_scheme: exam.scheme.is_some(),
        rows: &grade_rows,
        incomplete_students: incomplete,
        ungraded: &ungraded,
        unresolved_conflicts: conflicts,
        cover,
    });
    // Only a render this backend run finished is trusted for upload: its job
    // records the covers it used and when it started.
    let job = pdf_jobs::get(&s.pdf_jobs, name).await;
    let done = job.as_ref().filter(|j| j.status == pdf_jobs::PdfJobStatus::Done);
    let pdf_blockers = dsv::pdf_blockers(&dsv::PdfFacts {
        job_done: done.is_some(),
        filename: done.and_then(|j| j.filename.as_deref()),
        scanned_pdf: done.and_then(|j| j.scanned_pdf.as_deref()),
        linked_scan: linked_scan.as_deref(),
        covers_missing: done.map_or(0, |j| j.covers_missing.len()),
        students: done.and_then(|j| j.students),
        roster: rows.len(),
        current: done.is_some_and(|j| j.started_at >= exam.last_updated),
    });
    let on_disk = format!("{name}_results.pdf");
    let results_pdf = done
        .and_then(|j| j.filename.clone())
        .or_else(|| s.config.graded_dir().join(&on_disk).is_file().then_some(on_disk));
    let pdf_key = done
        .map(|j| format!("{}@{}", j.filename.clone().unwrap_or_default(), j.started_at))
        .unwrap_or_default();
    let fingerprint = dsv::fingerprint(link.as_ref(), &grade_rows, &pdf_key);
    let preview = DaisyPreview {
        link,
        id_column: "PERSONID".into(),
        rows: grade_rows,
        incomplete_students: incomplete as u32,
        ungraded,
        cover_state: cover,
        results_pdf,
        can_submit_grades: blockers.is_empty(),
        can_upload_pdf: blockers.is_empty() && pdf_blockers.is_empty(),
        blockers,
        pdf_blockers,
        fingerprint,
        submissions,
        last_iexam_pull,
    };
    Ok(DaisyState { preview, exam, results })
}

/// What a Daisy submission of this exam would contain and what blocks it.
/// Read-only: nothing is sent to Daisy.
async fn daisy_preview(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<Json<DaisyPreview>> {
    Ok(Json(daisy_state(&s, &name).await?.preview))
}

async fn daisy_submit_grades(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Json(req): Json<DaisySubmitRequest>,
) -> AppResult<Json<DaisySubmission>> {
    daisy_submit(&s, &name, DaisyAction::Grades, req).await.map(Json)
}

async fn daisy_upload_pdf(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Json(req): Json<DaisySubmitRequest>,
) -> AppResult<Json<DaisySubmission>> {
    daisy_submit(&s, &name, DaisyAction::GradedPdf, req).await.map(Json)
}

/// WRITE to Daisy, only past every gate: no other submission running, every
/// blocker clear (recomputed here, so no client can skip one: nothing goes out
/// while any question still needs grading), and the caller reviewed exactly
/// this state (`fingerprint`). Every attempt is logged, failures included.
async fn daisy_submit(
    s: &AppState,
    name: &str,
    action: DaisyAction,
    req: DaisySubmitRequest,
) -> AppResult<DaisySubmission> {
    let _running = s
        .daisy_submit
        .try_lock()
        .map_err(|_| AppError::Conflict("another Daisy submission is running".into()))?;
    let st = daisy_state(s, name).await?;
    let p = &st.preview;
    let mut blockers = p.blockers.clone();
    if action == DaisyAction::GradedPdf {
        blockers.extend(p.pdf_blockers.iter().cloned());
    }
    if !blockers.is_empty() {
        return Err(AppError::Conflict(format!("not submitted: {}", blockers.join("; "))));
    }
    if req.fingerprint != p.fingerprint {
        return Err(AppError::Conflict(
            "not submitted: the exam changed since this preview; review it again".into(),
        ));
    }
    let link = p.link.clone().ok_or_else(|| AppError::Conflict("no Daisy sitting".into()))?;
    let mode = (action == DaisyAction::Grades)
        .then(|| req.mode.ok_or_else(|| AppError::BadRequest("choose an import mode".into())))
        .transpose()?;
    // Bridge paths are relative to the shared data dir.
    let (file, path, endpoint) = if action == DaisyAction::Grades {
        let (_, bytes) = store::build_daisy_xlsx(&st.exam, &st.results)?;
        let dir = s.config.graded_dir().join("daisy_submissions");
        std::fs::create_dir_all(&dir)?;
        // Millisecond stamp: every attempt keeps its own file for the audit log.
        let file = format!(
            "{}_{}_{}.xlsx",
            store::sanitize_name(name),
            link.examtillf_id,
            chrono::Local::now().format("%Y%m%d_%H%M%S_%3f")
        );
        std::fs::write(dir.join(&file), bytes)?;
        let file = format!("daisy_submissions/{file}");
        (file.clone(), format!("graded_exams/{file}"), "/daisy/import-grades")
    } else {
        let file = p.results_pdf.clone().unwrap_or_default();
        (file.clone(), format!("graded_exams/{file}"), "/daisy/upload-graded")
    };
    #[derive(Deserialize)]
    struct Sent {
        status_code: u16,
    }
    let sent: AppResult<Sent> = dsv::post(
        &s.http,
        &s.config.dsv_bridge_url,
        endpoint,
        &json!({
            "examtillf_id": link.examtillf_id,
            "momenttillf_id": link.momenttillf_id,
            "path": path,
            "mode": mode,
            "id_column": p.id_column,
        }),
    )
    .await;
    let record = DaisySubmission {
        at: store::now_iso(),
        action,
        examtillf_id: link.examtillf_id,
        mode,
        students: p.rows.len() as u32,
        file,
        status_code: sent.as_ref().ok().map(|r| r.status_code),
        error: sent.as_ref().err().map(ToString::to_string),
    };
    {
        let conn = s.db().await;
        store::log_daisy_submission(&conn, name, &record).await?;
    }
    sent?;
    Ok(record)
}

async fn get_conflicts(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<Json<Vec<domain::GradeConflict>>> {
    let conn = s.db().await;
    Ok(Json(store::list_conflicts(&conn, &name).await?))
}

async fn resolve_conflict(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Json(req): Json<ResolveReq>,
) -> AppResult<StatusCode> {
    let conn = s.db().await;
    if req.choose == "incoming" {
        let conflicts = store::list_conflicts(&conn, &name).await?;
        if let Some(c) = conflicts
            .iter()
            .find(|c| c.output_col == req.output_col && c.row_id == req.row_id)
        {
            let item = GradedItem {
                row_id: c.row_id.clone(),
                input_text: c.input_text.clone(),
                grade: c.incoming_grade.clone(),
                timestamp: store::now_iso(),
            };
            store::put_graded_item(&conn, &name, &c.output_col, &item, &c.incoming_source, "").await?;
        }
    }
    store::clear_conflicts_for(&conn, &name, &req.output_col, &req.row_id).await?;
    store::touch(&conn, &name).await?;
    Ok(StatusCode::NO_CONTENT)
}

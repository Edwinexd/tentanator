//! iExam/Daisy integration (issue #8) through the dsv-bridge service.
//!
//! The bridge (`dsv-bridge/`, Python + dsv-wrapper) is the only component that
//! holds SU credentials. It lists Daisy sittings and iExam quizzes, downloads
//! iExam reports (into `exams_in_raw/`) and Daisy scans (into `scans/`), and,
//! only when switched on, submits to Daisy. The domain logic lives here and in
//! `routes`: which sitting an exam belongs to, combining the fetched reports,
//! linking the fetched scan for cover validation, and deciding whether a
//! submission may happen at all.
//!
//! Submitting (grade import, graded-PDF upload) is refused unless every
//! blocker is cleared: the backend recomputes them on each submit, so a client
//! cannot skip them. In particular nothing is sent while any student still has
//! a question that needs grading. A submit must carry the fingerprint of the preview
//! the user reviewed, so a change after the preview (a regrade, a new PDF)
//! refuses the submit instead of sending something nobody looked at.

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use ts_rs::TS;

use crate::covers::CoverState;
use crate::error::{AppError, AppResult};

/// Bridge calls that only list things.
const LIST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);
/// Downloads: iExam reports and Daisy's scan PDF (built on request, ~35 MB).
const FETCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15 * 60);

/// Whether the iExam/Daisy integration can be used.
#[derive(Clone, Debug, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub struct DsvStatus {
    /// A bridge URL is configured.
    pub enabled: bool,
    /// The bridge answered its health check.
    pub reachable: bool,
    /// The bridge has SU credentials.
    pub configured: bool,
    pub error: Option<String>,
}

/// A Daisy examination sitting of a course offering.
#[derive(Clone, Debug, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub struct DaisySitting {
    pub examtillf_id: u32,
    pub momenttillf_id: u32,
    /// Examination component, e.g. "Tentamen, 4 hp (Salsskrivning) (IDST)".
    pub examination: String,
    /// Sitting heading, e.g. "Omtenta, 2026-12-07 09-12" (empty for undated).
    pub title: String,
    pub iexam_course_id: Option<u32>,
}

/// A Daisy course offering ("moment" instance in one semester).
#[derive(Clone, Debug, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub struct DaisyCourse {
    pub momenttillf_id: u32,
    /// Course code (Daisy's "beteckning"), e.g. "IDSV".
    pub code: String,
    pub name: String,
    /// e.g. "HT2026".
    pub semester: String,
}

/// The current semester label: HT runs August-January, VT February-July.
pub fn current_semester(today: chrono::NaiveDate) -> String {
    use chrono::Datelike;
    let (y, m) = (today.year(), today.month());
    if m >= 8 {
        format!("HT{y}")
    } else if m == 1 {
        format!("HT{}", y - 1)
    } else {
        format!("VT{y}")
    }
}

/// Exam name and sheet file stem for a sitting, in the existing naming style
/// (`IDSV-HT2026-1207-0900-1200`, `IDSV_HT2026_2026-12-07_0900-1200`), from a
/// sitting title like "Omtenta, 2026-12-07 09-12". None for an undated title.
pub fn sitting_names(code: &str, semester: &str, title: &str) -> Option<(String, String)> {
    let words: Vec<&str> = title.split_whitespace().collect();
    let at = words.iter().position(|w| {
        let b = w.as_bytes();
        b.len() == 10 && b[4] == b'-' && b[7] == b'-' && w.replace('-', "").parse::<u32>().is_ok()
    })?;
    let date = words[at];
    let (from, to) = words.get(at + 1)?.split_once('-')?;
    let (from, to): (u32, u32) = (from.parse().ok()?, to.parse().ok()?);
    let times = format!("{from:02}00-{to:02}00");
    let mmdd = date[5..].replace('-', "");
    Some((
        format!("{code}-{semester}-{mmdd}-{times}"),
        format!("{code}_{semester}_{date}_{times}"),
    ))
}

/// Fetch a quiz from iExam; with the Daisy course and sitting it belongs to,
/// the sheet is named after the sitting and the exam name/course/link are
/// suggested, so creating the exam links it to Daisy.
#[derive(Clone, Debug, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub struct IExamFetchRequest {
    pub cmid: u32,
    #[ts(optional)]
    pub output_name: Option<String>,
    #[ts(optional)]
    pub course: Option<DaisyCourse>,
    #[ts(optional)]
    pub sitting: Option<DaisySitting>,
}

/// The result of pulling points graded in iExam (a three-way merge against
/// iExam as last read): cells changed in iExam and untouched here are taken,
/// cells changed on both sides differently are queued as conflicts.
#[derive(Clone, Debug, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub struct IExamPoints {
    /// The fetched sheet, under `exams_in_raw/iexam_points/`.
    pub file: String,
    pub at: String,
    /// Points taken from iExam, per question.
    pub pulled: Vec<QuestionCount>,
    /// Changed in iExam and here, differently: queued for review.
    pub conflicts: u32,
    /// Answers with no grade here and no points in iExam, per question.
    pub still_ungraded: Vec<QuestionCount>,
}

/// A point cell as the merge sees it: the points, or "" when iExam has none
/// (e.g. "Requires grading", "-", empty).
pub fn points_value(cell: &str) -> String {
    let v = cell.trim().replace(',', ".");
    if crate::grade::evaluate_grade(&v).is_some() {
        v
    } else {
        String::new()
    }
}

/// Report files the bridge downloaded into `exams_in_raw/`.
#[derive(Deserialize)]
pub struct FetchedReports {
    pub grades_file: String,
    pub responses_file: String,
}

/// A quiz activity in an iExam course.
#[derive(Clone, Debug, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub struct IExamQuiz {
    pub cmid: u32,
    pub name: String,
}

/// The Daisy sitting an exam belongs to.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub struct DaisyLink {
    pub momenttillf_id: u32,
    pub examtillf_id: u32,
    pub iexam_course_id: Option<u32>,
}

/// One row of the Daisy grade import: the student id and final grade.
#[derive(Clone, Debug, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub struct DaisyGradeRow {
    pub id: String,
    pub grade: String,
}

/// A question and a number of students (e.g. still ungraded, or newly graded).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub struct QuestionCount {
    pub label: String,
    pub students: u32,
}

/// How Daisy's grade import treats grades already in the sitting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, TS)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub enum GradeImportMode {
    /// Add grades; students already graded in Daisy keep theirs.
    LaggTill,
    /// Replace grades of the students in the sheet.
    Ersatt,
    /// Replace grades and clear those of students missing from the sheet.
    ErsattOchTom,
}

/// What gets sent to Daisy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, TS)]
#[serde(rename_all = "snake_case")]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub enum DaisyAction {
    /// The grade import sheet (`importeraBetyg.jspa`).
    Grades,
    /// The results PDF with cover pages (`laddaUppBetygsattaTentor.jspa`).
    GradedPdf,
}

/// A submit: what the user reviewed (`fingerprint` from the preview) and, for
/// grades, the import mode.
#[derive(Clone, Debug, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub struct DaisySubmitRequest {
    pub fingerprint: String,
    #[ts(optional)]
    pub mode: Option<GradeImportMode>,
}

/// One attempted submission, kept as an audit log (failures included).
#[derive(Clone, Debug, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub struct DaisySubmission {
    pub at: String,
    pub action: DaisyAction,
    pub examtillf_id: u32,
    pub mode: Option<GradeImportMode>,
    pub students: u32,
    /// The file sent, under `graded_exams/`.
    pub file: String,
    /// Daisy's HTTP status, when it answered.
    pub status_code: Option<u16>,
    pub error: Option<String>,
}

/// What a Daisy submission of this exam would contain, and what blocks it.
#[derive(Clone, Debug, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub struct DaisyPreview {
    pub link: Option<DaisyLink>,
    /// Daisy's id kind for column A of the import sheet.
    pub id_column: String,
    pub rows: Vec<DaisyGradeRow>,
    /// Students with at least one question still needing grading.
    pub incomplete_students: u32,
    pub ungraded: Vec<QuestionCount>,
    pub cover_state: CoverState,
    /// Latest finished results PDF (the graded exams Daisy would receive).
    pub results_pdf: Option<String>,
    /// Block both actions.
    pub blockers: Vec<String>,
    /// Block only the graded-PDF upload.
    pub pdf_blockers: Vec<String>,
    pub can_submit_grades: bool,
    pub can_upload_pdf: bool,
    /// Identifies exactly what this preview shows; a submit must echo it.
    pub fingerprint: String,
    /// Earlier submissions of this exam, newest first.
    pub submissions: Vec<DaisySubmission>,
    /// When points were last pulled from iExam.
    pub last_iexam_pull: Option<String>,
}

/// iExam reports fetched for a quiz and combined into one exam sheet.
#[derive(Clone, Debug, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub struct IExamFetch {
    pub grades_file: String,
    pub responses_file: String,
    /// Combined exam sheet in `exams/`, ready to create an exam from.
    pub filename: String,
    pub students: u32,
    pub questions: u32,
    pub dropped_columns: Vec<String>,
    /// Exam name to create, from the sitting (when one was given).
    pub suggested_name: Option<String>,
    /// Course tag for the exam (the Daisy course code).
    pub course: Option<String>,
    /// Daisy link to store when the exam is created.
    pub link: Option<DaisyLink>,
}

/// The facts a submission decision rests on.
pub struct SubmitFacts<'a> {
    pub link: Option<&'a DaisyLink>,
    pub has_scheme: bool,
    pub rows: &'a [DaisyGradeRow],
    pub incomplete_students: usize,
    pub ungraded: &'a [QuestionCount],
    pub unresolved_conflicts: usize,
    pub cover: CoverState,
}

/// Everything standing between this exam and any Daisy submission.
pub fn preview_blockers(f: &SubmitFacts) -> Vec<String> {
    let mut b = Vec::new();
    if f.link.is_none() {
        b.push("No Daisy sitting linked to this exam".to_string());
    }
    if !f.has_scheme {
        b.push("No grade scheme, so there are no final grades".to_string());
    } else if f.rows.is_empty() {
        b.push("No students to report".to_string());
    }
    if f.incomplete_students > 0 {
        let which: Vec<String> =
            f.ungraded.iter().map(|q| format!("{} ({})", q.label, q.students)).collect();
        b.push(format!(
            "{} student{} still {} questions that need grading: {}",
            f.incomplete_students,
            if f.incomplete_students == 1 { "" } else { "s" },
            if f.incomplete_students == 1 { "has" } else { "have" },
            which.join(", ")
        ));
    }
    if f.unresolved_conflicts > 0 {
        b.push(format!("{} unresolved grade import conflict(s)", f.unresolved_conflicts));
    }
    let blank = f.rows.iter().filter(|r| r.grade.trim().is_empty()).count();
    if blank > 0 {
        b.push(format!("{blank} student(s) have no final grade"));
    }
    if f.cover != CoverState::Ready {
        b.push("Front pages are not validated against the roster".to_string());
    }
    b
}

/// The results PDF this exam would upload, as the latest render job saw it.
pub struct PdfFacts<'a> {
    pub job_done: bool,
    pub filename: Option<&'a str>,
    /// The scan the PDF's cover pages came from (None: rendered without covers).
    pub scanned_pdf: Option<&'a str>,
    pub linked_scan: Option<&'a str>,
    pub covers_missing: usize,
    pub students: Option<u32>,
    pub roster: usize,
    /// The render started after the last change to grades/scheme/config.
    pub current: bool,
}

/// What additionally blocks uploading the graded PDF. Only a render finished by
/// this backend run counts: its job records the covers and when it started.
pub fn pdf_blockers(p: &PdfFacts) -> Vec<String> {
    let mut b = Vec::new();
    if !p.job_done || p.filename.is_none() {
        b.push(
            "No results PDF rendered since the backend started: generate it with cover pages"
                .to_string(),
        );
        return b;
    }
    if p.scanned_pdf.is_none() {
        b.push("The results PDF has no cover pages: generate it with them".into());
    } else if p.scanned_pdf != p.linked_scan {
        b.push("The results PDF's cover pages are not from the linked scan".into());
    }
    if p.covers_missing > 0 {
        b.push(format!("The results PDF is missing {} cover page(s)", p.covers_missing));
    }
    if p.students.map(|n| n as usize) != Some(p.roster) {
        b.push("The results PDF does not cover every student".into());
    }
    if !p.current {
        b.push("Grading changed after the results PDF was generated: regenerate it".into());
    }
    b
}

/// Stable identifier of what a preview shows (link, every row, the PDF file).
pub fn fingerprint(link: Option<&DaisyLink>, rows: &[DaisyGradeRow], pdf: &str) -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    link.map(|l| (l.momenttillf_id, l.examtillf_id)).hash(&mut h);
    for r in rows {
        (&r.id, &r.grade).hash(&mut h);
    }
    pdf.hash(&mut h);
    format!("{:016x}", h.finish())
}

fn bridge_url(base: &str, path: &str) -> AppResult<String> {
    if base.is_empty() {
        return Err(AppError::Bridge("not enabled (DSV_BRIDGE_URL is not set)".into()));
    }
    Ok(format!("{}{}", base.trim_end_matches('/'), path))
}

/// Decode a bridge response, surfacing its FastAPI `detail` on failure.
async fn decode<T: DeserializeOwned>(resp: reqwest::Response) -> AppResult<T> {
    let status = resp.status();
    if !status.is_success() {
        let detail = resp
            .json::<Value>()
            .await
            .ok()
            .and_then(|v| v.get("detail").map(|d| d.as_str().map_or(d.to_string(), str::to_string)))
            .unwrap_or_else(|| status.to_string());
        return Err(AppError::Bridge(detail));
    }
    resp.json().await.map_err(|e| AppError::Bridge(format!("bad response: {e}")))
}

pub async fn get<T: DeserializeOwned>(
    http: &reqwest::Client,
    base: &str,
    path: &str,
    query: &[(&str, String)],
) -> AppResult<T> {
    let resp = http
        .get(bridge_url(base, path)?)
        .query(query)
        .timeout(LIST_TIMEOUT)
        .send()
        .await
        .map_err(|e| AppError::Bridge(format!("unreachable: {e}")))?;
    decode(resp).await
}

pub async fn post<T: DeserializeOwned>(
    http: &reqwest::Client,
    base: &str,
    path: &str,
    body: &Value,
) -> AppResult<T> {
    let resp = http
        .post(bridge_url(base, path)?)
        .json(body)
        .timeout(FETCH_TIMEOUT)
        .send()
        .await
        .map_err(|e| AppError::Bridge(format!("unreachable: {e}")))?;
    decode(resp).await
}

/// Health of the bridge; never fails (reports problems in the status).
pub async fn status(http: &reqwest::Client, base: &str) -> DsvStatus {
    if base.is_empty() {
        return DsvStatus { enabled: false, reachable: false, configured: false, error: None };
    }
    let health = get::<Value>(http, base, "/health", &[]).await;
    if let Err(e) = health {
        return DsvStatus { enabled: true, reachable: false, configured: false, error: Some(e.to_string()) };
    }
    let configured = health.ok().and_then(|v| v.get("configured").and_then(Value::as_bool));
    DsvStatus { enabled: true, reachable: true, configured: configured.unwrap_or(false), error: None }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link() -> DaisyLink {
        DaisyLink { momenttillf_id: 7689, examtillf_id: 24481, iexam_course_id: Some(477) }
    }

    fn row(id: &str, grade: &str) -> DaisyGradeRow {
        DaisyGradeRow { id: id.into(), grade: grade.into() }
    }

    fn facts<'a>(l: Option<&'a DaisyLink>, rows: &'a [DaisyGradeRow]) -> SubmitFacts<'a> {
        SubmitFacts {
            link: l,
            has_scheme: true,
            rows,
            incomplete_students: 0,
            ungraded: &[],
            unresolved_conflicts: 0,
            cover: CoverState::Ready,
        }
    }

    #[test]
    fn complete_exam_has_no_blockers() {
        let l = link();
        let rows = [row("1", "A"), row("2", "F")];
        assert!(preview_blockers(&facts(Some(&l), &rows)).is_empty());
    }

    #[test]
    fn ungraded_questions_block() {
        let l = link();
        let rows = [row("1", "A")];
        let ungraded = [QuestionCount { label: "Points 4".into(), students: 88 }];
        let f = SubmitFacts { incomplete_students: 1, ungraded: &ungraded, ..facts(Some(&l), &rows) };
        let b = preview_blockers(&f);
        assert_eq!(b.len(), 1);
        assert!(b[0].contains("need grading") && b[0].contains("Points 4 (88)"));
    }

    #[test]
    fn missing_pieces_are_listed() {
        let rows = [row("1", "")];
        let f = SubmitFacts {
            cover: CoverState::Invalid,
            unresolved_conflicts: 2,
            ..facts(None, &rows)
        };
        let b = preview_blockers(&f);
        assert_eq!(b.len(), 4);
        assert!(b.iter().any(|x| x.contains("No Daisy sitting")));
        assert!(b.iter().any(|x| x.contains("conflict")));
        assert!(b.iter().any(|x| x.contains("no final grade")));
        assert!(b.iter().any(|x| x.contains("Front pages")));
    }

    fn pdf<'a>() -> PdfFacts<'a> {
        PdfFacts {
            job_done: true,
            filename: Some("x_results.pdf"),
            scanned_pdf: Some("scan.pdf"),
            linked_scan: Some("scan.pdf"),
            covers_missing: 0,
            students: Some(3),
            roster: 3,
            current: true,
        }
    }

    #[test]
    fn pdf_must_be_current_with_linked_covers() {
        assert!(pdf_blockers(&pdf()).is_empty());
        assert_eq!(pdf_blockers(&PdfFacts { job_done: false, ..pdf() }).len(), 1);
        assert_eq!(pdf_blockers(&PdfFacts { scanned_pdf: None, ..pdf() }).len(), 1);
        assert_eq!(pdf_blockers(&PdfFacts { scanned_pdf: Some("old.pdf"), ..pdf() }).len(), 1);
        assert_eq!(pdf_blockers(&PdfFacts { covers_missing: 1, ..pdf() }).len(), 1);
        assert_eq!(pdf_blockers(&PdfFacts { students: Some(2), ..pdf() }).len(), 1);
        assert_eq!(pdf_blockers(&PdfFacts { current: false, ..pdf() }).len(), 1);
    }

    #[test]
    fn fingerprint_changes_with_any_grade() {
        let l = link();
        let a = fingerprint(Some(&l), &[row("1", "A")], "p.pdf");
        assert_eq!(a, fingerprint(Some(&l), &[row("1", "A")], "p.pdf"));
        assert_ne!(a, fingerprint(Some(&l), &[row("1", "B")], "p.pdf"));
        assert_ne!(a, fingerprint(Some(&l), &[row("1", "A")], "q.pdf"));
        assert_ne!(a, fingerprint(None, &[row("1", "A")], "p.pdf"));
    }

    #[test]
    fn import_modes_match_daisy() {
        // Serialized exactly as Daisy's `importMode` values.
        assert_eq!(serde_json::to_value(GradeImportMode::ErsattOchTom).unwrap(), "ERSATT_OCH_TOM");
        let m: GradeImportMode = serde_json::from_str("\"LAGG_TILL\"").unwrap();
        assert_eq!(m, GradeImportMode::LaggTill);
    }

    #[test]
    fn sitting_names_follow_existing_style() {
        let (name, file) = sitting_names("IDSV", "HT2026", "Omtenta, 2026-12-07 09-12").unwrap();
        assert_eq!(name, "IDSV-HT2026-1207-0900-1200");
        assert_eq!(file, "IDSV_HT2026_2026-12-07_0900-1200");
        assert!(sitting_names("IDSV", "HT2026", "").is_none());
    }

    #[test]
    fn points_values() {
        assert_eq!(points_value(" 1,50 "), "1.50");
        assert_eq!(points_value("Requires grading"), "");
        assert_eq!(points_value("-"), "");
    }

    /// The pull's three-way merge, base = iExam as last read.
    #[test]
    fn pull_merge_cases() {
        use crate::snapshot::{merge, Merge};
        // Needed grading at last read, still ungraded here: take iExam's points.
        assert_eq!(merge(Some(""), "", "1"), Merge::New);
        // iExam regraded, untouched here: take it.
        assert_eq!(merge(Some("1"), "1", "0.5"), Merge::Update);
        // iExam unchanged since last read: keep ours, whatever it is.
        assert_eq!(merge(Some("1"), "0", "1"), Merge::Same);
        // Graded here and in iExam, differently: conflict.
        assert_eq!(merge(Some(""), "0.5", "1"), Merge::Conflict);
        // Graded the same on both sides: nothing to do.
        assert_eq!(merge(Some(""), "1", "1"), Merge::Same);
    }

    #[test]
    fn semesters() {
        let d = |m| chrono::NaiveDate::from_ymd_opt(2026, m, 15).unwrap();
        assert_eq!(current_semester(d(1)), "HT2025");
        assert_eq!(current_semester(d(2)), "VT2026");
        assert_eq!(current_semester(d(7)), "VT2026");
        assert_eq!(current_semester(d(12)), "HT2026");
    }

    #[test]
    fn disabled_bridge_is_a_bridge_error() {
        assert!(matches!(bridge_url("", "/health"), Err(AppError::Bridge(_))));
        assert_eq!(bridge_url("http://b:8010/", "/health").unwrap(), "http://b:8010/health");
    }
}

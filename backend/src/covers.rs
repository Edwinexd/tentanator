//! Front-page (cover) scan validation.
//!
//! Daisy front pages carry a barcode with the student id. A scan is only
//! usable for an exam when its decoded cover ids equal the exam roster exactly:
//! equal counts are not enough (a sitting once had the same count with a
//! different id on each side). The decode runs in the results renderer and
//! takes minutes on a first pass over a large scan, so it runs on its own task
//! and the status endpoint reports `checking` until it lands. Results are kept
//! in memory keyed by file name, size and mtime, so a replaced scan is checked
//! again; the roster side is read live on every status request, so a changed
//! exam file or id column re-validates without any cache to invalidate.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::Arc;

use futures::future::{BoxFuture, FutureExt, Shared};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Mutex;
use ts_rs::TS;

/// A first decode of a large scan (hundreds of pages) is slow; the renderer
/// caches it on disk, so this is paid once a file.
const COVER_DECODE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15 * 60);

type CheckFuture = Shared<BoxFuture<'static, Result<Vec<String>, String>>>;

/// In-flight and finished cover decodes, by scan identity (`cache_key`).
pub type CoverChecks = Arc<Mutex<HashMap<String, CheckFuture>>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, TS)]
#[serde(rename_all = "lowercase")]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub enum CoverState {
    /// No scan linked to the exam yet (or the linked file is gone).
    Missing,
    /// The linked scan's barcodes are being decoded.
    Checking,
    /// Decoded, but the cover ids differ from the roster.
    Invalid,
    /// Cover ids equal the roster exactly.
    Ready,
    /// The ids could not be decoded (renderer disabled or failed).
    Unavailable,
}

/// Validation status of an exam's linked front-page scan.
#[derive(Clone, Debug, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../web/src/lib/generated/")]
pub struct CoverStatus {
    pub exam: String,
    pub state: CoverState,
    pub scanned_pdf: Option<String>,
    pub roster_count: u32,
    pub cover_count: Option<u32>,
    /// Roster ids with no cover in the scan.
    pub missing_ids: Vec<String>,
    /// Cover ids in the scan that are not on the roster.
    pub unexpected_ids: Vec<String>,
    pub error: Option<String>,
}

/// Roster and cover ids compared: (missing from scan, unexpected in scan).
pub fn diff_ids(roster: &[String], covers: &[String]) -> (Vec<String>, Vec<String>) {
    let r: BTreeSet<&str> = roster.iter().map(String::as_str).collect();
    let c: BTreeSet<&str> = covers.iter().map(String::as_str).collect();
    let missing = r.difference(&c).map(|s| s.to_string()).collect();
    let unexpected = c.difference(&r).map(|s| s.to_string()).collect();
    (missing, unexpected)
}

/// Build the status for a finished decode. Ready only when both id sets agree
/// and the roster is non-empty.
pub fn evaluate(exam: &str, scan: &str, roster: &[String], covers: &[String]) -> CoverStatus {
    let (missing_ids, unexpected_ids) = diff_ids(roster, covers);
    let ready = !roster.is_empty() && missing_ids.is_empty() && unexpected_ids.is_empty();
    CoverStatus {
        exam: exam.to_string(),
        state: if ready { CoverState::Ready } else { CoverState::Invalid },
        scanned_pdf: Some(scan.to_string()),
        roster_count: roster.len() as u32,
        cover_count: Some(covers.iter().collect::<BTreeSet<_>>().len() as u32),
        missing_ids,
        unexpected_ids,
        error: None,
    }
}

/// A status with no decoded covers (missing, checking or unavailable).
pub fn pending(
    exam: &str,
    state: CoverState,
    scan: Option<&str>,
    roster: &[String],
    error: Option<String>,
) -> CoverStatus {
    CoverStatus {
        exam: exam.to_string(),
        state,
        scanned_pdf: scan.map(str::to_string),
        roster_count: roster.len() as u32,
        cover_count: None,
        missing_ids: Vec::new(),
        unexpected_ids: Vec::new(),
        error,
    }
}

/// Identity of a scan on disk: a replaced file (new size or mtime) is a new key.
fn cache_key(filename: &str, path: &Path) -> String {
    let meta = std::fs::metadata(path).ok();
    let len = meta.as_ref().map(|m| m.len()).unwrap_or(0);
    let mtime = meta
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{filename}|{len}|{mtime}")
}

/// The decode for `filename` at `path`, started on its own task if not already
/// cached or running. A failed decode is dropped from the cache once observed
/// (see `peek`), so a later request retries it.
pub async fn check(
    checks: &CoverChecks,
    http: &reqwest::Client,
    renderer_url: &str,
    filename: &str,
    path: &Path,
) -> CheckFuture {
    let key = cache_key(filename, path);
    let mut map = checks.lock().await;
    if let Some(f) = map.get(&key) {
        return f.clone();
    }
    let url = format!("{}/covers", renderer_url.trim_end_matches('/'));
    let fut = decode(http.clone(), url, filename.to_string()).boxed().shared();
    // Drive it to completion even if no request is awaiting it.
    tokio::spawn(fut.clone());
    map.insert(key, fut.clone());
    fut
}

/// Result of a decode if it has finished. A failure is evicted so the next
/// call to `check` starts a fresh attempt.
pub async fn peek(
    checks: &CoverChecks,
    filename: &str,
    path: &Path,
    fut: &CheckFuture,
) -> Option<Result<Vec<String>, String>> {
    let out = fut.peek().cloned();
    if matches!(out, Some(Err(_))) {
        checks.lock().await.remove(&cache_key(filename, path));
    }
    out
}

async fn decode(http: reqwest::Client, url: String, filename: String) -> Result<Vec<String>, String> {
    let resp = http
        .post(&url)
        .timeout(COVER_DECODE_TIMEOUT)
        .json(&json!({ "scanned_pdf": filename }))
        .send()
        .await
        .map_err(|e| format!("cannot reach renderer: {e}"))?;
    if !resp.status().is_success() {
        let st = resp.status();
        let t = resp.text().await.unwrap_or_default();
        return Err(format!("renderer {st}: {t}"));
    }
    let v: Value = resp.json().await.map_err(|e| format!("bad renderer response: {e}"))?;
    v.get("ids")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
        .ok_or_else(|| "renderer response has no cover ids".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn equal_sets_are_ready() {
        let s = evaluate("e", "s.pdf", &ids(&["1", "2"]), &ids(&["2", "1"]));
        assert_eq!(s.state, CoverState::Ready);
        assert_eq!(s.cover_count, Some(2));
        assert!(s.missing_ids.is_empty() && s.unexpected_ids.is_empty());
    }

    #[test]
    fn equal_counts_with_different_ids_are_invalid() {
        let s = evaluate("e", "s.pdf", &ids(&["1", "2"]), &ids(&["1", "3"]));
        assert_eq!(s.state, CoverState::Invalid);
        assert_eq!(s.missing_ids, ids(&["2"]));
        assert_eq!(s.unexpected_ids, ids(&["3"]));
    }

    #[test]
    fn extra_covers_are_reported_as_unexpected() {
        let s = evaluate("e", "s.pdf", &ids(&["1"]), &ids(&["1", "9", "8"]));
        assert_eq!(s.state, CoverState::Invalid);
        assert!(s.missing_ids.is_empty());
        assert_eq!(s.unexpected_ids, ids(&["8", "9"]));
    }

    #[test]
    fn empty_roster_is_never_ready() {
        let s = evaluate("e", "s.pdf", &[], &[]);
        assert_eq!(s.state, CoverState::Invalid);
    }
}

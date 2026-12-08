//! Turso (the Rust SQLite rewrite) storage layer: connection + schema + helpers.
//!
//! Optional TEXT columns use an empty-string sentinel rather than NULL to keep
//! Turso parameter binding simple. Embedding vectors are stored as little-endian
//! f32 BLOBs.

use turso::Builder;

/// Open (and create if needed) a local Turso database.
pub async fn open(path: &str) -> turso::Result<turso::Database> {
    Builder::new_local(path).build().await
}

/// Create the schema if it does not already exist.
pub async fn init_schema(conn: &turso::Connection) -> turso::Result<()> {
    // The central object: one row per examination.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS exams (
            name TEXT PRIMARY KEY,
            exam_file TEXT NOT NULL,
            id_columns TEXT NOT NULL,
            input_columns TEXT NOT NULL,
            output_columns TEXT NOT NULL,
            course TEXT NOT NULL DEFAULT '',
            last_updated TEXT NOT NULL DEFAULT '',
            archived INTEGER NOT NULL DEFAULT 0,
            scheme TEXT NOT NULL DEFAULT ''
        )",
        (),
    )
    .await?;

    // The Daisy front-page scan linked to an exam (validated against its
    // roster). A separate table so existing databases need no migration.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS cover_scans (
            exam TEXT PRIMARY KEY,
            scanned_pdf TEXT NOT NULL
        )",
        (),
    )
    .await?;

    // iExam's point cells as last read (the base of the three-way merge when
    // pulling points graded in iExam; "" = no points yet, i.e. needs grading).
    // A cell never stored is still as in the exam's original sheet.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS iexam_reads (
            exam TEXT NOT NULL,
            output_col TEXT NOT NULL,
            row_id TEXT NOT NULL,
            value TEXT NOT NULL,
            PRIMARY KEY (exam, output_col, row_id)
        )",
        (),
    )
    .await?;
    conn.execute(
        "CREATE TABLE IF NOT EXISTS iexam_pulls (exam TEXT PRIMARY KEY, at TEXT NOT NULL)",
        (),
    )
    .await?;

    // Every attempted Daisy submission (audit log; kept when an exam is
    // deleted). action/mode hold the serde names of DaisyAction/GradeImportMode.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS daisy_submissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            exam TEXT NOT NULL,
            at TEXT NOT NULL,
            action TEXT NOT NULL,
            examtillf_id INTEGER NOT NULL,
            mode TEXT NOT NULL DEFAULT '',
            students INTEGER NOT NULL,
            file TEXT NOT NULL,
            status_code INTEGER NOT NULL DEFAULT 0,
            error TEXT NOT NULL DEFAULT ''
        )",
        (),
    )
    .await?;

    // The Daisy examination sitting an exam belongs to (iExam/Daisy
    // integration). iexam_course_id 0 = the sitting has no iExam course.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS daisy_links (
            exam TEXT PRIMARY KEY,
            momenttillf_id INTEGER NOT NULL,
            examtillf_id INTEGER NOT NULL,
            iexam_course_id INTEGER NOT NULL DEFAULT 0
        )",
        (),
    )
    .await?;

    // Lightweight named grading sessions, children of an exam.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS sessions (
            exam TEXT NOT NULL,
            name TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT '',
            last_updated TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (exam, name)
        )",
        (),
    )
    .await?;

    conn.execute(
        "CREATE TABLE IF NOT EXISTS questions (
            exam TEXT NOT NULL,
            output_col TEXT NOT NULL,
            question_name TEXT NOT NULL DEFAULT '',
            input_column TEXT NOT NULL DEFAULT '',
            exam_question TEXT NOT NULL DEFAULT '',
            sample_answer TEXT NOT NULL DEFAULT '',
            global_question_id TEXT NOT NULL DEFAULT '',
            sampling_result TEXT NOT NULL DEFAULT '',
            var TEXT NOT NULL DEFAULT '',
            qgroup TEXT NOT NULL DEFAULT '',
            qtype TEXT NOT NULL DEFAULT '',
            max_points REAL NOT NULL DEFAULT 0,
            position INTEGER NOT NULL DEFAULT 0,
            estimate TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (exam, output_col)
        )",
        (),
    )
    .await?;

    // One canonical grade per (exam, question, student). `session` records which
    // session recorded it; `source` records provenance (manual / imported:...).
    conn.execute(
        "CREATE TABLE IF NOT EXISTS graded_items (
            exam TEXT NOT NULL,
            output_col TEXT NOT NULL,
            row_id TEXT NOT NULL,
            input_text TEXT NOT NULL DEFAULT '',
            grade TEXT NOT NULL DEFAULT '',
            timestamp TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL DEFAULT '',
            session TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (exam, output_col, row_id)
        )",
        (),
    )
    .await?;

    conn.execute(
        "CREATE TABLE IF NOT EXISTS caches (
            exam TEXT NOT NULL,
            kind TEXT NOT NULL,
            input_column TEXT NOT NULL,
            row_id TEXT NOT NULL,
            vector BLOB NOT NULL,
            PRIMARY KEY (exam, kind, input_column, row_id)
        )",
        (),
    )
    .await?;

    conn.execute(
        "CREATE TABLE IF NOT EXISTS graded_pool (
            global_question_id TEXT NOT NULL,
            source_exam TEXT NOT NULL,
            row_id TEXT NOT NULL,
            input_text TEXT NOT NULL DEFAULT '',
            grade TEXT NOT NULL DEFAULT '',
            timestamp TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (global_question_id, source_exam, row_id)
        )",
        (),
    )
    .await?;

    // The app-wide global question bank: reference questions managed in-app
    // (imported from CSV). Not scoped to any exam or course - the bank is global.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS global_bank_questions (
            bank TEXT NOT NULL,
            qid TEXT NOT NULL,
            q_se TEXT NOT NULL DEFAULT '',
            q_en TEXT NOT NULL DEFAULT '',
            ans_se TEXT NOT NULL DEFAULT '',
            ans_en TEXT NOT NULL DEFAULT '',
            chapter TEXT NOT NULL DEFAULT '',
            subject TEXT NOT NULL DEFAULT '',
            qtype TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (bank, qid)
        )",
        (),
    )
    .await?;

    // Embeddings of the bank questions (one vector per question per language).
    conn.execute(
        "CREATE TABLE IF NOT EXISTS global_bank_vectors (
            bank TEXT NOT NULL,
            qid TEXT NOT NULL,
            lang TEXT NOT NULL,
            vector BLOB NOT NULL,
            PRIMARY KEY (bank, qid, lang)
        )",
        (),
    )
    .await?;

    conn.execute(
        "CREATE TABLE IF NOT EXISTS grade_conflicts (
            exam TEXT NOT NULL,
            output_col TEXT NOT NULL,
            row_id TEXT NOT NULL,
            existing_grade TEXT NOT NULL DEFAULT '',
            existing_source TEXT NOT NULL DEFAULT '',
            incoming_grade TEXT NOT NULL DEFAULT '',
            incoming_source TEXT NOT NULL DEFAULT '',
            input_text TEXT NOT NULL DEFAULT '',
            timestamp TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (exam, output_col, row_id, incoming_source)
        )",
        (),
    )
    .await?;

    Ok(())
}

pub fn f32s_to_blob(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn blob_to_f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[cfg(test)]
mod spike {
    use super::*;

    // Confirms the Turso features the store relies on: composite primary keys,
    // BLOB columns, parameterized queries, and BEGIN/COMMIT.
    #[tokio::test]
    async fn turso_supports_what_we_need() -> turso::Result<()> {
        let dir = std::env::temp_dir().join(format!("tt-turso-spike-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("spike.db");
        let db = open(path.to_str().unwrap()).await?;
        let conn = db.connect()?;

        conn.execute(
            "CREATE TABLE IF NOT EXISTS t (a TEXT, b TEXT, v BLOB, PRIMARY KEY(a, b))",
            (),
        )
        .await?;
        conn.execute(
            "INSERT INTO t (a, b, v) VALUES (?, ?, ?)",
            ("s1", "c1", vec![1u8, 2, 3]),
        )
        .await?;
        conn.execute("DELETE FROM t WHERE a = ? AND b = ?", ("s1", "c1")).await?;
        conn.execute(
            "INSERT INTO t (a, b, v) VALUES (?, ?, ?)",
            ("s1", "c1", db_blob(&[4.0, 5.0])),
        )
        .await?;

        conn.execute("BEGIN", ()).await?;
        conn.execute(
            "INSERT INTO t (a, b, v) VALUES (?, ?, ?)",
            ("s2", "c1", Vec::<u8>::new()),
        )
        .await?;
        conn.execute("COMMIT", ()).await?;

        let mut rows = conn.query("SELECT a, v FROM t WHERE a = ?", ("s1",)).await?;
        let mut seen = 0;
        while let Some(row) = rows.next().await? {
            let a: String = row.get(0)?;
            let v: Vec<u8> = row.get(1)?;
            assert_eq!(a, "s1");
            assert_eq!(blob_to_f32s(&v), vec![4.0, 5.0]);
            seen += 1;
        }
        assert_eq!(seen, 1);

        let mut count = conn.query("SELECT COUNT(*) FROM t", ()).await?;
        let n: i64 = count.next().await?.unwrap().get(0)?;
        assert_eq!(n, 2);

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    fn db_blob(v: &[f32]) -> Vec<u8> {
        f32s_to_blob(v)
    }
}

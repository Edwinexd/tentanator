// Typed client for the Tentanator Rust backend. The web app holds no grading
// logic; every call hits the API described in ../../ARCHITECTURE.md.
//
// An exam is the central object; sessions are lightweight grading passes under
// an exam. Exam *files* on disk live under /api/exam-files.
//
// The domain DTOs below are GENERATED from the Rust backend structs via ts-rs
// (see web/src/lib/generated/). Do not hand-edit them. Change the Rust struct
// and regenerate (`cd backend && cargo test export_bindings`). Request/response
// transport shapes that have no dedicated Rust struct stay hand-written here.

import type { AIGradeSuggestion } from './generated/AIGradeSuggestion'
import type { CoverState } from './generated/CoverState'
import type { CoverStatus } from './generated/CoverStatus'
import type { DaisyAction } from './generated/DaisyAction'
import type { DaisyCourse } from './generated/DaisyCourse'
import type { DaisyGradeRow } from './generated/DaisyGradeRow'
import type { DaisyLink } from './generated/DaisyLink'
import type { DaisyPreview } from './generated/DaisyPreview'
import type { DaisySitting } from './generated/DaisySitting'
import type { DaisySubmission } from './generated/DaisySubmission'
import type { DaisySubmitRequest } from './generated/DaisySubmitRequest'
import type { GradeImportMode } from './generated/GradeImportMode'
import type { QuestionCount } from './generated/QuestionCount'
import type { DsvStatus } from './generated/DsvStatus'
import type { IExamFetch } from './generated/IExamFetch'
import type { IExamFetchRequest } from './generated/IExamFetchRequest'
import type { IExamPoints } from './generated/IExamPoints'
import type { IExamQuiz } from './generated/IExamQuiz'
import type { Exam } from './generated/Exam'
import type { ExamSummary } from './generated/ExamSummary'
import type { GradeChange } from './generated/GradeChange'
import type { GradeConflict } from './generated/GradeConflict'
import type { GradeGap } from './generated/GradeGap'
import type { GradeLift } from './generated/GradeLift'
import type { GradeRule } from './generated/GradeRule'
import type { GradeScheme } from './generated/GradeScheme'
import type { GradeStats } from './generated/GradeStats'
import type { GlobalBankMatch } from './generated/GlobalBankMatch'
import type { GradedItem } from './generated/GradedItem'
import type { ImportResult } from './generated/ImportResult'
import type { LiftSource } from './generated/LiftSource'
import type { PdfJob } from './generated/PdfJob'
import type { PdfJobStatus } from './generated/PdfJobStatus'
import type { PointChange } from './generated/PointChange'
import type { QuestionGrades } from './generated/QuestionGrades'
import type { SamplingResult } from './generated/SamplingResult'
import type { SchemeConst } from './generated/SchemeConst'
import type { SchemeVar } from './generated/SchemeVar'
import type { SecondPassImport } from './generated/SecondPassImport'
import type { SecondPassQuestion } from './generated/SecondPassQuestion'
import type { SecondPassReport } from './generated/SecondPassReport'
import type { SecondPassStudent } from './generated/SecondPassStudent'
import type { Session } from './generated/Session'
import type { SessionSummary } from './generated/SessionSummary'
import type { StudentResult } from './generated/StudentResult'
import type { WorkspaceInfo } from './generated/WorkspaceInfo'

export type {
  AIGradeSuggestion,
  CoverState,
  CoverStatus,
  DaisyGradeRow,
  DaisyLink,
  DaisyPreview,
  DaisyAction,
  DaisyCourse,
  DaisySubmission,
  DaisySubmitRequest,
  GradeImportMode,
  IExamFetchRequest,
  IExamPoints,
  QuestionCount,
  DaisySitting,
  DsvStatus,
  IExamFetch,
  IExamQuiz,
  Exam,
  ExamSummary,
  GradeChange,
  GradeConflict,
  GradeGap,
  GradeLift,
  GradeRule,
  GradeScheme,
  GradeStats,
  GlobalBankMatch,
  GradedItem,
  ImportResult,
  LiftSource,
  PdfJob,
  PdfJobStatus,
  PointChange,
  QuestionGrades,
  SamplingResult,
  SchemeConst,
  SchemeVar,
  SecondPassImport,
  SecondPassQuestion,
  SecondPassReport,
  SecondPassStudent,
  Session,
  SessionSummary,
  StudentResult,
  WorkspaceInfo,
}

const API_BASE: string =
  (import.meta.env.VITE_API_BASE as string | undefined) ?? 'http://127.0.0.1:8787'

// ---------------------------------------------------------------------------
// Response structs (transport shapes without a dedicated Rust struct)
// ---------------------------------------------------------------------------

export interface ResultsResponse {
  results: StudentResult[]
  distribution: Record<string, number>
  stats: GradeStats | null
  total_students: number
  complete: number
  has_scheme: boolean
  unresolved_conflicts: number
}

export interface ColMapping {
  column: string
  output_col: string
}
export interface ConflictSample {
  output_col: string
  row_id: string
  existing: string
  incoming: string
}
export interface ImportSummary {
  new: number
  /** Edited in the sheet over a stored grade unchanged since export. */
  updated: number
  same: number
  conflict: number
  skipped: number
  unknown_ids: number
  conflicts: ConflictSample[]
  /** The sheet carries the export state column (auto-mapped, three-way merge). */
  snapshot: boolean
  /** Mappings used (auto-detected when the request had none). */
  mappings: ColMapping[]
}
export interface SecondPassImportReq {
  file: string
  dry_run?: boolean
}
export interface QuestionConfigUpdate {
  col: string
  var: string
  group: string
  qtype: string
  max_points: number
  position: number
  estimate?: string
}

export interface QuestionStatus {
  graded: number
  valid_graded: number
  external: number
  icl_ready: boolean
  min_icl_examples: number
  sampling_result: SamplingResult | null
}

export interface RenderQuestion {
  label: string
  group: string
  qtype: string
  response: string
  points: number | null
  max: number
  estimated: boolean
}
export interface RenderStudent {
  id: string
  grade: string
  rounded_from: string | null
  total: number
  questions: RenderQuestion[]
}
export interface RenderData {
  exam: string
  students: RenderStudent[]
}

export interface ScanMatch {
  filename: string
  covers: number | null
  needed: number
  matches: boolean
  missing_ids: string[]
  unexpected_ids: string[]
}

export interface DetectedColumns {
  id_columns: string[]
  input_columns: string[]
  output_columns: string[]
}

export interface SchemeText {
  text: string
}

export interface CombineMoodleResp {
  filename: string
  students: number
  questions: number
  dropped_columns: string[]
}

export interface GlobalBankInfo {
  name: string
  questions: number
}
export interface GlobalBankStatus {
  banks: GlobalBankInfo[]
  total_questions: number
  indexed_vectors: number
}
export interface GlobalBankReindexResp {
  embedded: number
  total_questions: number
}
export interface GlobalBankMatches {
  language: string
  matches: GlobalBankMatch[]
}

// ---------------------------------------------------------------------------
// Request structs
// ---------------------------------------------------------------------------

export interface CreateExam {
  exam_file: string
  id_columns: string[]
  input_columns: string[]
  output_columns: string[]
  name?: string
  course?: string
  /** Daisy sitting to link the new exam to (from an iExam fetch). */
  daisy_link?: DaisyLink | null
}

export interface ExamMeta {
  course: string | null
}

export interface ColumnsReq {
  id_columns: string[]
  input_columns: string[]
  output_columns: string[]
}

export interface CreateSessionReq {
  name?: string
}

export interface QuestionMeta {
  exam_question?: string | null
  sample_answer?: string | null
  global_question_id?: string | null
}

export interface SamplingReq {
  algorithm: Algorithm
  n_samples?: number
}

export interface GradeReq {
  row_id: string
  grade: string
  session?: string
}

export interface SuggestReq {
  row_id: string
}

/** `id_column`/`mappings` may be omitted for a sheet with the export state column. */
export interface ImportReq {
  file: string
  id_column?: string
  mappings?: ColMapping[]
  label?: string
}

export interface ResolveReq {
  output_col: string
  row_id: string
  choose: string
}

export interface ResultsPdfReq {
  scanned_pdf?: string | null
}

export type ExamRow = Record<string, string>
export type Algorithm = 'random' | 'maximin'

// ---------------------------------------------------------------------------
// Plumbing
// ---------------------------------------------------------------------------

async function req<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method,
    headers: body !== undefined ? { 'content-type': 'application/json' } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  })
  if (!res.ok) {
    let message = res.statusText
    try {
      const data = (await res.json()) as { error?: string }
      if (data.error) message = data.error
    } catch {
      // non-JSON error body
    }
    throw new Error(`HTTP ${res.status}: ${message}`)
  }
  if (res.status === 204) return undefined as T
  return (await res.json()) as T
}

const enc = encodeURIComponent

async function triggerDownload(method: string, path: string, body?: unknown): Promise<void> {
  const res = await fetch(`${API_BASE}${path}`, {
    method,
    headers: body !== undefined ? { 'content-type': 'application/json' } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  })
  if (!res.ok) {
    let message = res.statusText
    try {
      const d = (await res.json()) as { error?: string }
      if (d.error) message = d.error
    } catch {
      /* */
    }
    throw new Error(`HTTP ${res.status}: ${message}`)
  }
  const blob = await res.blob()
  const cd = res.headers.get('content-disposition') ?? ''
  const m = /filename="?([^"]+)"?/.exec(cd)
  const filename = m ? m[1] : 'download'
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  URL.revokeObjectURL(url)
}

async function uploadBinary(
  kind: 'exams' | 'scans' | 'raw',
  file: File,
): Promise<{ filename: string }> {
  const res = await fetch(`${API_BASE}/api/files/${kind}/${enc(file.name)}`, {
    method: 'PUT',
    body: file,
  })
  if (!res.ok) {
    let message = res.statusText
    try {
      const d = (await res.json()) as { error?: string }
      if (d.error) message = d.error
    } catch {
      // non-JSON
    }
    throw new Error(`HTTP ${res.status}: ${message}`)
  }
  return (await res.json()) as { filename: string }
}

export const api = {
  // --- health ---
  health: () => req<{ status: string }>('GET', '/api/health'),

  // --- exam files on disk ---
  listExamFiles: () => req<string[]>('GET', '/api/exam-files'),
  listScans: () => req<string[]>('GET', '/api/scans'),
  listExamScans: (name: string) => req<ScanMatch[]>('GET', `/api/exams/${enc(name)}/scans`),
  examColumns: (file: string) => req<string[]>('GET', `/api/exam-files/${enc(file)}/columns`),
  examRows: (file: string) =>
    req<{ rows: ExamRow[] }>('GET', `/api/exam-files/${enc(file)}/rows`).then((r) => r.rows),
  detectColumns: (file: string) =>
    req<DetectedColumns>('GET', `/api/exam-files/${enc(file)}/detect`),
  uploadExamFile: (file: File) => uploadBinary('exams', file),
  uploadScan: (file: File) => uploadBinary('scans', file),
  uploadRawFile: (file: File) => uploadBinary('raw', file),
  // Combine two raw Moodle dumps (grades + responses) into one exam file.
  combineMoodle: (gradesFile: string, responsesFile: string, outputName?: string) =>
    req<CombineMoodleResp>('POST', '/api/exam-files/combine-moodle', {
      grades_file: gradesFile,
      responses_file: responsesFile,
      output_name: outputName,
    }),

  // --- exams (the central entity) ---
  listExams: (opts: { archived?: boolean; course?: string } = {}) => {
    const params = new URLSearchParams()
    if (opts.archived) params.set('archived', 'true')
    if (opts.course) params.set('course', opts.course)
    return req<ExamSummary[]>('GET', `/api/exams?${params.toString()}`)
  },
  createExam: (payload: CreateExam) => req<Exam>('POST', '/api/exams', payload),
  getExam: (name: string) => req<Exam>('GET', `/api/exams/${enc(name)}`),
  updateExam: (name: string, meta: ExamMeta) =>
    req<Exam>('PUT', `/api/exams/${enc(name)}`, meta),
  updateExamColumns: (name: string, body: ColumnsReq) =>
    req<Exam>('PUT', `/api/exams/${enc(name)}/columns`, body),
  archiveExam: (name: string) => req<void>('POST', `/api/exams/${enc(name)}/archive`),
  unarchiveExam: (name: string) => req<void>('POST', `/api/exams/${enc(name)}/unarchive`),
  deleteExam: (name: string) => req<void>('DELETE', `/api/exams/${enc(name)}`),

  // --- legacy import (old Python-app data -> new format, on demand) ---
  listLegacyWorkspaces: () => req<WorkspaceInfo[]>('GET', '/api/legacy-workspaces'),
  importWorkspace: (name: string) =>
    req<ImportResult>('POST', `/api/legacy-workspaces/${enc(name)}/import`),
  legacySessionsInfo: () => req<{ count: number }>('GET', '/api/legacy-sessions'),
  importLegacySessions: () =>
    req<{ imported_exams: string[] }>('POST', '/api/legacy-sessions/import'),

  // --- sessions (grading passes under an exam) ---
  listSessions: (exam: string) =>
    req<SessionSummary[]>('GET', `/api/exams/${enc(exam)}/sessions`),
  createSession: (exam: string, name?: string) =>
    req<Session>('POST', `/api/exams/${enc(exam)}/sessions`, { name } satisfies CreateSessionReq),
  deleteSession: (exam: string, session: string) =>
    req<void>('DELETE', `/api/exams/${enc(exam)}/sessions/${enc(session)}`),

  // --- questions & grading ---
  putQuestion: (name: string, col: string, meta: QuestionMeta) =>
    req<QuestionGrades>('PUT', `/api/exams/${enc(name)}/questions/${enc(col)}`, meta),
  sampling: (name: string, col: string, algorithm: Algorithm, nSamples?: number) =>
    req<SamplingResult>(
      'POST',
      `/api/exams/${enc(name)}/questions/${enc(col)}/sampling`,
      (nSamples !== undefined
        ? { algorithm, n_samples: nSamples }
        : { algorithm }) satisfies SamplingReq,
    ),
  grade: (name: string, col: string, rowId: string, grade: string, session?: string) =>
    req<QuestionGrades>('POST', `/api/exams/${enc(name)}/questions/${enc(col)}/grade`, {
      row_id: rowId,
      grade,
      session,
    } satisfies GradeReq),
  ungrade: (name: string, col: string, rowId: string) =>
    req<QuestionGrades>(
      'DELETE',
      `/api/exams/${enc(name)}/questions/${enc(col)}/grade/${enc(rowId)}`,
    ),
  suggest: (name: string, col: string, rowId: string) =>
    req<AIGradeSuggestion>('POST', `/api/exams/${enc(name)}/questions/${enc(col)}/suggest`, {
      row_id: rowId,
    } satisfies SuggestReq),
  questionStatus: (name: string, col: string) =>
    req<QuestionStatus>('GET', `/api/exams/${enc(name)}/questions/${enc(col)}/status`),
  autoMatch: (name: string, col: string, language?: string, topK?: number) =>
    req<GlobalBankMatches>(
      'POST',
      `/api/exams/${enc(name)}/questions/${enc(col)}/auto-match`,
      { language: language ?? null, top_k: topK ?? null },
    ),

  // --- global question bank (app-wide; not exam/course-scoped) ---
  globalBankStatus: () => req<GlobalBankStatus>('GET', '/api/global-bank'),
  globalBankReindex: () => req<GlobalBankReindexResp>('POST', '/api/global-bank/reindex'),
  // Import a bank CSV (already uploaded via uploadRawFile) into the DB.
  globalBankImport: (file: string, bank?: string) =>
    req<{ bank: string; imported: number }>('POST', '/api/global-bank/import', {
      file,
      bank: bank ?? null,
    }),
  globalBankSearch: (query: string, language?: string, topK?: number) =>
    req<GlobalBankMatches>('POST', '/api/global-bank/search', {
      query,
      language: language ?? null,
      top_k: topK ?? null,
    }),

  // --- scheme, config & results ---
  // The readable scheme DSL grammar lives in the backend; clients round-trip
  // through these instead of parsing/emitting it themselves.
  schemeParse: (text: string) => req<GradeScheme>('POST', '/api/scheme/parse', { text }),
  schemeEmit: (scheme: GradeScheme) =>
    req<SchemeText>('POST', '/api/scheme/emit', scheme).then((r) => r.text),
  putScheme: (name: string, scheme: GradeScheme) =>
    req<void>('PUT', `/api/exams/${enc(name)}/scheme`, scheme),
  putQuestionsConfig: (name: string, updates: QuestionConfigUpdate[]) =>
    req<Exam>('PUT', `/api/exams/${enc(name)}/questions-config`, updates),
  getResults: (name: string) => req<ResultsResponse>('GET', `/api/exams/${enc(name)}/results`),
  previewResults: (name: string, scheme: GradeScheme) =>
    req<ResultsResponse>('POST', `/api/exams/${enc(name)}/results`, scheme),
  renderData: (name: string) =>
    req<RenderData>('GET', `/api/exams/${enc(name)}/render-data`),

  // --- imports & conflicts ---
  importPreview: (name: string, body: ImportReq) =>
    req<ImportSummary>('POST', `/api/exams/${enc(name)}/import/preview`, body),
  importApply: (name: string, body: ImportReq) =>
    req<ImportSummary>('POST', `/api/exams/${enc(name)}/import/apply`, body),
  getConflicts: (name: string) =>
    req<GradeConflict[]>('GET', `/api/exams/${enc(name)}/conflicts`),
  resolveConflict: (name: string, body: ResolveReq) =>
    req<void>('POST', `/api/exams/${enc(name)}/conflicts/resolve`, body),

  // --- second pass (students close to a better grade) ---
  secondPass: (name: string, margin: number) =>
    req<SecondPassReport>('GET', `/api/exams/${enc(name)}/second-pass?margin=${margin}`),
  secondPassImport: (name: string, body: SecondPassImportReq) =>
    req<SecondPassImport>('POST', `/api/exams/${enc(name)}/second-pass/import`, body),
  exportSecondPass: (name: string, margin: number) =>
    triggerDownload('POST', `/api/exams/${enc(name)}/export/second-pass`, { margin }),

  // --- exports & downloads ---
  exportExam: (name: string) => triggerDownload('POST', `/api/exams/${enc(name)}/export`),
  exportDaisy: (name: string) => triggerDownload('POST', `/api/exams/${enc(name)}/export/daisy`),
  exportCsv: (name: string) => triggerDownload('POST', `/api/exams/${enc(name)}/export/csv`),
  downloadGraded: (filename: string) => triggerDownload('GET', `/api/graded/${enc(filename)}`),
  // Results PDF renders as a background job: POST starts it (or returns the
  // one already running) and returns at once; GET polls the exam's latest job
  // (null if none since backend start). The finished file comes from
  // downloadGraded(job.filename).
  exportResultsPdf: (name: string, scannedPdf?: string) =>
    req<PdfJob>('POST', `/api/exams/${enc(name)}/export/results-pdf`, {
      scanned_pdf: scannedPdf ?? null,
    } satisfies ResultsPdfReq),
  resultsPdfJob: (name: string) =>
    req<PdfJob | null>('GET', `/api/exams/${enc(name)}/export/results-pdf`),
  // Daisy front-page scan linked to the exam, validated id-by-id against the
  // roster. GET never blocks: state is 'checking' while barcodes decode.
  coverScan: (name: string) => req<CoverStatus>('GET', `/api/exams/${enc(name)}/cover-scan`),
  setCoverScan: (name: string, scannedPdf: string | null) =>
    req<CoverStatus>('PUT', `/api/exams/${enc(name)}/cover-scan`, { scanned_pdf: scannedPdf }),

  // --- iExam/Daisy integration (read-only, via the dsv-bridge) ---
  dsvStatus: () => req<DsvStatus>('GET', '/api/dsv/status'),
  dsvSittings: (momenttillfId: number) =>
    req<DaisySitting[]>('GET', `/api/dsv/sittings?momenttillf_id=${momenttillfId}`),
  iexamQuizzes: (courseId: number) =>
    req<IExamQuiz[]>('GET', `/api/dsv/iexam/courses/${courseId}/quizzes`),
  // Download the quiz's grades + responses from iExam and combine them.
  dsvCourses: (code: string, semester?: string) =>
    req<DaisyCourse[]>(
      'GET',
      `/api/dsv/courses?code=${encodeURIComponent(code)}` +
        (semester ? `&semester=${encodeURIComponent(semester)}` : ''),
    ),
  iexamFetch: (body: IExamFetchRequest) =>
    req<IExamFetch>('POST', '/api/dsv/iexam/fetch', body),
  daisyLink: (name: string) => req<DaisyLink | null>('GET', `/api/exams/${enc(name)}/daisy-link`),
  setDaisyLink: (name: string, link: DaisyLink | null) =>
    req<DaisyLink | null>('PUT', `/api/exams/${enc(name)}/daisy-link`, link),
  // Fetch the linked sitting's scan from Daisy and link it as the cover scan.
  daisyFetchScan: (name: string) =>
    req<CoverStatus>('POST', `/api/exams/${enc(name)}/daisy/fetch-scan`),
  daisyPreview: (name: string) =>
    req<DaisyPreview>('GET', `/api/exams/${enc(name)}/daisy/preview`),
  /** Pull points graded in iExam (three-way merge against iExam as last read). */
  iexamPoints: (name: string) =>
    req<IExamPoints>('POST', `/api/exams/${enc(name)}/iexam/points`),
  /** WRITE to Daisy: refused by the backend unless every blocker is clear. */
  daisySubmitGrades: (name: string, body: DaisySubmitRequest) =>
    req<DaisySubmission>('POST', `/api/exams/${enc(name)}/daisy/submit-grades`, body),
  /** WRITE to Daisy: refused by the backend unless every blocker is clear. */
  daisyUploadPdf: (name: string, body: DaisySubmitRequest) =>
    req<DaisySubmission>('POST', `/api/exams/${enc(name)}/daisy/upload-pdf`, body),
}

export function rowId(row: ExamRow, idColumns: string[]): string {
  return idColumns.map((c) => row[c] ?? '').join('_')
}

export function isMeaningful(text: string): boolean {
  const t = (text ?? '').trim()
  return t !== '' && t !== '-' && t !== 'N/A'
}

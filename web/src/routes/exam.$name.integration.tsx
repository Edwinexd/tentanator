import { createFileRoute } from '@tanstack/react-router'
import { useCallback, useEffect, useState } from 'react'
import { CloudDownload, Link2, ListChecks, Loader2, RefreshCw, Send, Unlink } from 'lucide-react'
import {
  api,
  type DaisyAction,
  type DaisyCourse,
  type DaisyLink,
  type DaisyPreview,
  type DaisySitting,
  type DaisySubmission,
  type GradeImportMode,
  type IExamPoints,
} from '#/lib/api'
import { ExamNav } from '#/components/ExamNav'
import { PageShell } from '#/components/PageShell'
import { CoverScanStatus } from '#/components/CoverScanStatus'
import { SittingPicker, dsvProblem, useDsvStatus } from '#/components/SittingPicker'
import { useCoverStatus } from '#/hooks/use-cover-status'
import { Alert, AlertDescription } from '#/components/ui/alert'
import { Button } from '#/components/ui/button'
import { Label } from '#/components/ui/label'
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from '#/components/ui/card'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '#/components/ui/select'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '#/components/ui/table'

export const Route = createFileRoute('/exam/$name/integration')({ component: IntegrationView })

function linkText(l: DaisyLink): string {
  return `Daisy sitting ${l.examtillf_id} (course offering ${l.momenttillf_id})` +
    (l.iexam_course_id ? `, iExam course ${l.iexam_course_id}` : '')
}

const MODES: { value: GradeImportMode; label: string }[] = [
  { value: 'LAGG_TILL', label: 'Add (students already graded in Daisy keep their grade)' },
  { value: 'ERSATT', label: 'Replace the grades of the students in the sheet' },
  { value: 'ERSATT_OCH_TOM', label: 'Replace, and clear students missing from the sheet' },
]

const ACTION_LABEL: Record<DaisyAction, string> = {
  grades: 'Grades',
  graded_pdf: 'Graded PDF',
}

function submissionText(s: DaisySubmission): string {
  const what = `${ACTION_LABEL[s.action]}${s.mode ? ` (${s.mode})` : ''}, ${s.students} students`
  const outcome = s.error ? `failed: ${s.error}` : `Daisy answered ${s.status_code ?? '?'}`
  return `${s.at.slice(0, 16).replace('T', ' ')}: ${what}, ${s.file}; ${outcome}`
}

function BlockerList({ items }: { items: string[] }) {
  if (items.length === 0) return null
  return (
    <ul className="list-disc space-y-1 pl-5 text-sm">
      {items.map((b) => <li key={b}>{b}</li>)}
    </ul>
  )
}

function counts(qs: { label: string; students: number }[]): string {
  const total = qs.reduce((n, q) => n + q.students, 0)
  return `${total}${qs.length ? ` (${qs.map((q) => `${q.label}: ${q.students}`).join(', ')})` : ''}`
}

function pointsText(p: IExamPoints): string {
  const pulled = p.pulled.length ? `Took ${counts(p.pulled)} points from iExam` : 'No new points in iExam'
  const conflicts = p.conflicts
    ? `; ${p.conflicts} graded differently here and in iExam, queued as conflicts on the Import tab`
    : ''
  const left = p.still_ungraded.length
    ? `. Still needs grading: ${counts(p.still_ungraded)} answers`
    : '. Every answer is graded'
  return `${pulled}${conflicts}${left}.`
}

/**
 * Points graded in iExam after the exam was created (e.g. a colleague grading
 * their questions there), merged three-way against iExam as last read.
 */
function IExamPointsCard({
  name,
  available,
  lastPull,
  onPulled,
}: {
  name: string
  available: boolean
  lastPull: string | null
  onPulled: () => void
}) {
  const [points, setPoints] = useState<IExamPoints | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function pull() {
    setError(null)
    setBusy(true)
    try {
      setPoints(await api.iexamPoints(name))
      onPulled()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2 text-lg">
          <RefreshCw className="h-5 w-5" />
          Points graded in iExam
        </CardTitle>
        <CardDescription>
          Pulls points graded directly in iExam (e.g. by a colleague). Compared with iExam as last
          read: changes there are taken unless the answer was also graded differently here, which
          becomes a conflict to review. Nothing graded here is overwritten.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        <p className="text-sm text-muted-foreground">
          {lastPull ? `Last pulled ${lastPull.slice(0, 16).replace('T', ' ')}.` : 'Not pulled since the exam was created.'}
        </p>
        {busy && (
          <p role="status" className="text-sm text-muted-foreground">
            Downloading the reports from iExam; this can take a minute…
          </p>
        )}
        {points && <p className="text-sm">{pointsText(points)}</p>}
        {error && <Alert variant="destructive"><AlertDescription>{error}</AlertDescription></Alert>}
      </CardContent>
      <CardFooter>
        <Button variant="secondary" disabled={!available || busy} onClick={() => { void pull() }}>
          {busy ? <Loader2 className="mr-1 h-4 w-4 animate-spin" /> : <RefreshCw className="mr-1 h-4 w-4" />}
          Pull points from iExam
        </Button>
      </CardFooter>
    </Card>
  )
}

function IntegrationView() {
  const { name } = Route.useParams()
  const dsv = useDsvStatus()
  const cover = useCoverStatus(name)
  const [courseCode, setCourseCode] = useState('')
  const [link, setLink] = useState<DaisyLink | null>(null)
  const [changing, setChanging] = useState(false)
  const [picked, setPicked] = useState<DaisySitting | null>(null)
  const [preview, setPreview] = useState<DaisyPreview | null>(null)
  const [mode, setMode] = useState<GradeImportMode>('LAGG_TILL')
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const loadPreview = useCallback(
    () => api.daisyPreview(name).then(setPreview).catch((e: Error) => setError(e.message)),
    [name],
  )

  useEffect(() => {
    api.daisyLink(name).then(setLink).catch((e: Error) => setError(e.message))
    api.getExam(name).then((e) => setCourseCode(e.course ?? '')).catch(() => {})
    void loadPreview()
  }, [name, loadPreview])

  async function run(label: string, fn: () => Promise<void>) {
    setError(null)
    setNotice(null)
    setBusy(label)
    try {
      await fn()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(null)
      await loadPreview()
    }
  }

  const saveLink = (l: DaisyLink | null) =>
    run('link', async () => {
      setLink(await api.setDaisyLink(name, l))
      setChanging(false)
      setPicked(null)
    })

  const fetchScan = () =>
    run('scan', async () => {
      await api.daisyFetchScan(name)
      await cover.refresh()
    })

  const submit = (action: DaisyAction) =>
    run('submit', async () => {
      if (!preview) return
      const body = { fingerprint: preview.fingerprint, mode: action === 'grades' ? mode : undefined }
      const s = action === 'grades'
        ? await api.daisySubmitGrades(name, body)
        : await api.daisyUploadPdf(name, body)
      setNotice(`${submissionText(s)}. Check the result in Daisy.`)
    })

  const problem = dsvProblem(dsv)
  const showPicker = !problem && (!link || changing)

  return (
    <PageShell>
      <ExamNav name={name} active="integration" />
      <h1 className="text-2xl font-bold">iExam &amp; Daisy integration</h1>
      {problem && <Alert><AlertDescription>{problem}</AlertDescription></Alert>}

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-lg">
            <Link2 className="h-5 w-5" />
            Daisy sitting
          </CardTitle>
          <CardDescription>
            The examination sitting in Daisy this exam belongs to. Exams created from Daisy on the
            new-exam page are linked already.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <p className="text-sm">{link ? linkText(link) : 'No sitting linked yet.'}</p>
          {showPicker && (
            <SittingPicker
              onPick={(_c: DaisyCourse | null, s: DaisySitting | null) => setPicked(s)}
              disabled={busy !== null}
              initialCode={courseCode}
              key={courseCode}
            />
          )}
        </CardContent>
        <CardFooter className="gap-2">
          {showPicker ? (
            <>
              <Button
                disabled={busy !== null || !picked}
                onClick={() => {
                  if (picked) {
                    void saveLink({
                      momenttillf_id: picked.momenttillf_id,
                      examtillf_id: picked.examtillf_id,
                      iexam_course_id: picked.iexam_course_id,
                    })
                  }
                }}
              >
                {busy === 'link' ? <Loader2 className="mr-1 h-4 w-4 animate-spin" /> : <Link2 className="mr-1 h-4 w-4" />}
                Link this sitting
              </Button>
              {changing && (
                <Button variant="ghost" onClick={() => setChanging(false)}>Cancel</Button>
              )}
            </>
          ) : (
            link && !problem && (
              <Button variant="outline" disabled={busy !== null} onClick={() => setChanging(true)}>
                Change sitting
              </Button>
            )
          )}
          {link && (
            <Button variant="ghost" disabled={busy !== null} onClick={() => { void saveLink(null) }}>
              <Unlink className="mr-1 h-4 w-4" />
              Unlink
            </Button>
          )}
        </CardFooter>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-lg">
            <CloudDownload className="h-5 w-5" />
            Front pages from Daisy
          </CardTitle>
          <CardDescription>
            Download the sitting's scanned exams (Daisy builds the PDF on request, so this is always
            the current scan) and validate its cover IDs against the roster.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <CoverScanStatus name={name} status={cover.status} detailed />
          {busy === 'scan' && (
            <p role="status" className="text-sm text-muted-foreground">
              Downloading the scan from Daisy; this can take a few minutes…
            </p>
          )}
        </CardContent>
        <CardFooter>
          <Button disabled={busy !== null || !link || problem !== null} onClick={() => { void fetchScan() }}>
            {busy === 'scan' ? <Loader2 className="mr-1 h-4 w-4 animate-spin" /> : <CloudDownload className="mr-1 h-4 w-4" />}
            Fetch scan from Daisy
          </Button>
        </CardFooter>
      </Card>

      <IExamPointsCard
        name={name}
        available={!problem && !!link?.iexam_course_id}
        lastPull={preview?.last_iexam_pull ?? null}
        onPulled={() => { void loadPreview() }}
      />

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-lg">
            <ListChecks className="h-5 w-5" />
            Report to Daisy
          </CardTitle>
          <CardDescription>
            Import the grades and upload the graded exams. Nothing can be sent while any question
            still needs grading, the front pages are not validated, or anything below is listed.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {preview && (
            <>
              <BlockerList items={preview.blockers} />
              {preview.blockers.length === 0 && (
                <p className="text-sm">Ready to import the grades.</p>
              )}
              {preview.pdf_blockers.length > 0 && (
                <div className="space-y-1">
                  <p className="text-sm font-medium">Graded PDF upload:</p>
                  <BlockerList items={preview.pdf_blockers} />
                </div>
              )}

              <div className="space-y-2">
                <Label>Grade import mode</Label>
                <Select
                  value={mode}
                  onValueChange={(v) => setMode(v as GradeImportMode)}
                  disabled={busy !== null}
                >
                  <SelectTrigger className="max-w-xl">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {MODES.map((m) => (
                      <SelectItem key={m.value} value={m.value}>{m.label}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <p className="text-sm text-muted-foreground">
                {preview.rows.length} student{preview.rows.length === 1 ? '' : 's'}, first column{' '}
                {preview.id_column}
                {preview.results_pdf ? `; results PDF ${preview.results_pdf}` : ''}.
              </p>
              {preview.rows.length > 0 && (
                <div className="max-h-96 overflow-auto rounded border">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>{preview.id_column}</TableHead>
                        <TableHead>Grade</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {preview.rows.map((r) => (
                        <TableRow key={r.id}>
                          <TableCell className="font-mono">{r.id}</TableCell>
                          <TableCell>{r.grade}</TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              )}

              {preview.submissions.length > 0 && (
                <div className="space-y-1">
                  <p className="text-sm font-medium">Sent to Daisy before</p>
                  <ul className="space-y-1 text-sm text-muted-foreground">
                    {preview.submissions.map((s) => <li key={s.at + s.action}>{submissionText(s)}</li>)}
                  </ul>
                </div>
              )}
            </>
          )}
          {notice && <Alert><AlertDescription>{notice}</AlertDescription></Alert>}
        </CardContent>
        {preview && (
          <CardFooter className="gap-2">
            <Button
              disabled={busy !== null || !preview.can_submit_grades}
              onClick={() => { void submit('grades') }}
            >
              {busy === 'submit' ? <Loader2 className="mr-1 h-4 w-4 animate-spin" /> : <Send className="mr-1 h-4 w-4" />}
              Import grades into Daisy
            </Button>
            <Button
              variant="outline"
              disabled={busy !== null || !preview.can_upload_pdf}
              onClick={() => { void submit('graded_pdf') }}
            >
              <Send className="mr-1 h-4 w-4" />
              Upload graded PDF to Daisy
            </Button>
          </CardFooter>
        )}
      </Card>

      {error && <Alert variant="destructive"><AlertDescription>{error}</AlertDescription></Alert>}
    </PageShell>
  )
}

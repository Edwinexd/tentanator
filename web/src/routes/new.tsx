import { createFileRoute, useNavigate } from '@tanstack/react-router'
import { useEffect, useState } from 'react'
import { api, type DaisyCourse, type DaisySitting, type IExamFetch, type IExamQuiz } from '#/lib/api'
import { SittingPicker, dsvProblem, sittingLabel, useDsvStatus } from '#/components/SittingPicker'
import {
  Card,
  CardHeader,
  CardTitle,
  CardDescription,
  CardContent,
  CardFooter,
} from '#/components/ui/card'
import { Button } from '#/components/ui/button'
import { Input } from '#/components/ui/input'
import { Label } from '#/components/ui/label'
import { Checkbox } from '#/components/ui/checkbox'
import { Alert, AlertDescription } from '#/components/ui/alert'
import { Separator } from '#/components/ui/separator'
import {
  Select,
  SelectTrigger,
  SelectValue,
  SelectContent,
  SelectItem,
} from '#/components/ui/select'
import { PageShell, PageHeader } from '#/components/PageShell'
import { CloudDownload, Loader2, Wand2 } from 'lucide-react'

export const Route = createFileRoute('/new')({ component: NewSession })

interface ColumnPickerProps {
  title: string
  columns: string[]
  selected: Set<string>
  onToggle: (col: string) => void
}

function ColumnPicker({ title, columns, selected, onToggle }: ColumnPickerProps) {
  if (columns.length === 0) return null
  return (
    <div className="space-y-2">
      <Label className="text-base font-medium">{title}</Label>
      <div className="max-h-48 space-y-1 overflow-y-auto rounded-md border p-2">
        {columns.map((col) => (
          <label key={col} className="flex items-center gap-2 py-0.5">
            <Checkbox
              checked={selected.has(col)}
              onCheckedChange={() => onToggle(col)}
            />
            <span className="text-sm">{col}</span>
          </label>
        ))}
      </div>
    </div>
  )
}

/**
 * Start from Daisy: pick the course and sitting, fetch its iExam quiz, and hand
 * the combined sheet (with suggested name, course and Daisy link) to the form.
 */
function FromDaisy({ onFetched }: { onFetched: (f: IExamFetch, label: string) => void }) {
  const dsv = useDsvStatus()
  const [course, setCourse] = useState<DaisyCourse | null>(null)
  const [sitting, setSitting] = useState<DaisySitting | null>(null)
  const [quizzes, setQuizzes] = useState<IExamQuiz[]>([])
  const [cmid, setCmid] = useState('')
  const [fetching, setFetching] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function pick(c: DaisyCourse | null, st: DaisySitting | null) {
    setCourse(c)
    setSitting(st)
    setQuizzes([])
    setCmid('')
    if (!st?.iexam_course_id) return
    setError(null)
    try {
      const qs = await api.iexamQuizzes(st.iexam_course_id)
      setQuizzes(qs)
      if (qs.length === 1) setCmid(String(qs[0].cmid))
      if (qs.length === 0) setError('That iExam course has no quiz.')
    } catch (e) {
      setError((e as Error).message)
    }
  }

  async function fetchQuiz() {
    if (!course || !sitting || !cmid) return
    setError(null)
    setFetching(true)
    try {
      const f = await api.iexamFetch({ cmid: Number(cmid), course, sitting })
      onFetched(f, sittingLabel(sitting))
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setFetching(false)
    }
  }

  const problem = dsvProblem(dsv)
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <CloudDownload className="h-5 w-5" />
          From Daisy &amp; iExam
        </CardTitle>
        <CardDescription>
          Choose the course and the sitting: its iExam quiz is downloaded and combined, and the exam
          is linked to the sitting in Daisy.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {problem ? (
          <p className="text-sm text-muted-foreground">{problem}</p>
        ) : (
          <>
            <SittingPicker onPick={(c, st) => { void pick(c, st) }} disabled={fetching} />
            {quizzes.length > 1 && (
              <Select value={cmid} onValueChange={setCmid} disabled={fetching}>
                <SelectTrigger>
                  <SelectValue placeholder="Choose the iExam quiz" />
                </SelectTrigger>
                <SelectContent>
                  {quizzes.map((q) => (
                    <SelectItem key={q.cmid} value={String(q.cmid)}>{q.name}</SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
            {quizzes.length === 1 && (
              <p className="text-sm text-muted-foreground">iExam quiz: {quizzes[0].name}</p>
            )}
            {fetching && (
              <p role="status" className="text-sm text-muted-foreground">
                Downloading the reports from iExam; this can take a minute…
              </p>
            )}
            {error && <Alert variant="destructive"><AlertDescription>{error}</AlertDescription></Alert>}
          </>
        )}
      </CardContent>
      {!problem && (
        <CardFooter className="justify-end">
          <Button onClick={() => { void fetchQuiz() }} disabled={fetching || !sitting || !cmid}>
            {fetching ? <Loader2 className="mr-1 h-4 w-4 animate-spin" /> : <CloudDownload className="mr-1 h-4 w-4" />}
            Fetch from iExam
          </Button>
        </CardFooter>
      )}
    </Card>
  )
}

function NewSession() {
  const navigate = useNavigate()
  const [exams, setExams] = useState<string[]>([])
  const [examFile, setExamFile] = useState('')
  const [columns, setColumns] = useState<string[]>([])
  const [idCols, setIdCols] = useState<Set<string>>(new Set())
  const [inputCols, setInputCols] = useState<Set<string>>(new Set())
  const [outputCols, setOutputCols] = useState<Set<string>>(new Set())
  const [name, setName] = useState('')
  const [course, setCourse] = useState('')
  const [detected, setDetected] = useState(0)
  const [error, setError] = useState<string | null>(null)
  // The sheet fetched from iExam and the sitting it came from; the link is
  // only stored while that sheet is still the selected file.
  const [fetched, setFetched] = useState<{ f: IExamFetch; label: string } | null>(null)
  const daisyLink = fetched && fetched.f.filename === examFile ? fetched.f.link : null

  async function applyFetched(f: IExamFetch, label: string) {
    setFetched({ f, label })
    setExams(await api.listExamFiles())
    setExamFile(f.filename)
    if (f.suggested_name) setName(f.suggested_name)
    if (f.course) setCourse(f.course)
  }

  useEffect(() => {
    api.listExamFiles().then(setExams).catch((e: Error) => setError(e.message))
  }, [])

  function applyDetection() {
    if (!examFile) return
    api
      .detectColumns(examFile)
      .then((d) => {
        setIdCols(new Set(d.id_columns))
        setInputCols(new Set(d.input_columns))
        setOutputCols(new Set(d.output_columns))
        setDetected(d.output_columns.length)
      })
      .catch((e: Error) => setError(e.message))
  }

  useEffect(() => {
    if (!examFile) {
      setColumns([])
      setIdCols(new Set())
      setInputCols(new Set())
      setOutputCols(new Set())
      setDetected(0)
      return
    }
    api
      .examColumns(examFile)
      .then(setColumns)
      .catch((e: Error) => setError(e.message))
    applyDetection()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [examFile])

  const toggle = (set: Set<string>, setter: (s: Set<string>) => void) => (col: string) => {
    const next = new Set(set)
    if (next.has(col)) next.delete(col)
    else next.add(col)
    setter(next)
  }

  async function create() {
    setError(null)
    const id = [...idCols]
    const inp = [...inputCols]
    const out = [...outputCols]
    if (!examFile) return setError('Select an exam file')
    if (id.length === 0) return setError('Select at least one ID column')
    if (inp.length === 0) return setError('Select at least one input (response) column')
    if (out.length === 0) return setError('Select at least one output (grade) column')
    try {
      const exam = await api.createExam({
        exam_file: examFile,
        id_columns: id,
        input_columns: inp,
        output_columns: out,
        name: name || undefined,
        course: course || undefined,
        daisy_link: daisyLink,
      })
      navigate({ to: '/exam/$name', params: { name: exam.name } })
    } catch (e) {
      setError((e as Error).message)
    }
  }

  return (
    <PageShell>
      <PageHeader title="New exam" />

      <FromDaisy onFetched={(f, label) => { void applyFetched(f, label).catch((e: Error) => setError(e.message)) }} />

      <Card>
        <CardHeader>
          <CardTitle>Exam file</CardTitle>
          <CardDescription>Choose a .xlsx or .csv file from the exams directory</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="space-y-2">
            <Label htmlFor="exam-file-select">File</Label>
            <Select value={examFile} onValueChange={setExamFile}>
              <SelectTrigger id="exam-file-select">
                <SelectValue placeholder="Select a file" />
              </SelectTrigger>
              <SelectContent>
                {exams.map((f) => (
                  <SelectItem key={f} value={f}>{f}</SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          {daisyLink && fetched && (
            <Alert>
              <AlertDescription>
                Fetched from iExam ({fetched.f.students} students, {fetched.f.questions} questions);
                the exam will be linked to Daisy sitting {fetched.label}.
              </AlertDescription>
            </Alert>
          )}

          {detected > 0 && (
            <Alert>
              <AlertDescription>
                Detected {detected} question pair(s). Adjust below if needed.
                <Button
                  variant="link"
                  size="sm"
                  className="ml-2 h-auto p-0"
                  onClick={() => applyDetection()}
                >
                  <Wand2 className="mr-1 h-3 w-3" />
                  Re-detect
                </Button>
              </AlertDescription>
            </Alert>
          )}

          <Separator />

          <ColumnPicker
            title="ID columns (student identifier)"
            columns={columns}
            selected={idCols}
            onToggle={toggle(idCols, setIdCols)}
          />
          <ColumnPicker
            title="Input columns (student response text)"
            columns={columns}
            selected={inputCols}
            onToggle={toggle(inputCols, setInputCols)}
          />
          <ColumnPicker
            title="Output columns (grade / score)"
            columns={columns}
            selected={outputCols}
            onToggle={toggle(outputCols, setOutputCols)}
          />
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Exam details</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="space-y-2">
            <Label htmlFor="exam-name">Name (leave empty to auto-generate)</Label>
            <Input
              id="exam-name"
              placeholder="e.g. Midterm 2026"
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="exam-course">Course (optional)</Label>
            <Input
              id="exam-course"
              placeholder="e.g. CS101"
              value={course}
              onChange={(e) => setCourse(e.target.value)}
            />
          </div>
        </CardContent>
        <CardFooter className="justify-end gap-2">
          {error && (
            <Alert variant="destructive" className="flex-1">
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}
          <Button onClick={create}>
            Create exam
          </Button>
        </CardFooter>
      </Card>
    </PageShell>
  )
}

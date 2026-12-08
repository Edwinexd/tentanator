import { useEffect, useState } from 'react'
import { Loader2, Search } from 'lucide-react'
import { api, type DaisyCourse, type DaisySitting, type DsvStatus } from '#/lib/api'
import { Alert, AlertDescription } from '#/components/ui/alert'
import { Button } from '#/components/ui/button'
import { Input } from '#/components/ui/input'
import { Label } from '#/components/ui/label'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '#/components/ui/select'

export function sittingLabel(s: DaisySitting): string {
  return `${s.title || s.examination} (Daisy ${s.examtillf_id})`
}

export function courseLabel(c: DaisyCourse): string {
  return `${c.code} ${c.name} (${c.semester})`
}

/** Why the iExam/Daisy integration can't be used, or null when it can. */
export function dsvProblem(status: DsvStatus | null): string | null {
  if (!status) return null
  if (!status.enabled) return 'The iExam/Daisy integration is not enabled (DSV_BRIDGE_URL is not set).'
  if (!status.reachable) return `The iExam/Daisy bridge is unreachable: ${status.error ?? 'unknown error'}`
  if (!status.configured) return 'The iExam/Daisy bridge has no SU credentials configured.'
  return null
}

/** The bridge status, loaded once. */
export function useDsvStatus() {
  const [status, setStatus] = useState<DsvStatus | null>(null)
  useEffect(() => {
    let active = true
    api.dsvStatus().then((s) => { if (active) setStatus(s) }).catch(() => {})
    return () => { active = false }
  }, [])
  return status
}

/**
 * Pick a Daisy course offering (search by course code, current semester unless
 * one is given), then one of its iExam sittings (tillfällen).
 */
export function SittingPicker({
  onPick,
  disabled = false,
  initialCode = '',
}: {
  onPick: (course: DaisyCourse | null, sitting: DaisySitting | null) => void
  disabled?: boolean
  initialCode?: string
}) {
  const [code, setCode] = useState(initialCode)
  const [semester, setSemester] = useState('')
  const [courses, setCourses] = useState<DaisyCourse[]>([])
  const [course, setCourse] = useState<DaisyCourse | null>(null)
  const [sittings, setSittings] = useState<DaisySitting[]>([])
  const [picked, setPicked] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function guarded(fn: () => Promise<void>) {
    setError(null)
    setLoading(true)
    try {
      await fn()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }

  async function chooseCourse(c: DaisyCourse | null) {
    setCourse(c)
    setSittings([])
    setPicked('')
    onPick(c, null)
    if (!c) return
    await guarded(async () => {
      // Only sittings held in iExam can be fetched and graded here.
      const list = (await api.dsvSittings(c.momenttillf_id)).filter((s) => s.iexam_course_id)
      setSittings(list)
      if (list.length === 0) setError('That course offering has no iExam sittings.')
    })
  }

  async function search() {
    if (!code.trim()) return setError('Enter the course code')
    await chooseCourse(null)
    let found: DaisyCourse[] = []
    await guarded(async () => {
      found = await api.dsvCourses(code.trim(), semester.trim() || undefined)
      setCourses(found)
      if (found.length === 0) setError('No course offering with that code in that semester.')
    })
    if (found.length === 1) await chooseCourse(found[0])
  }

  function chooseSitting(v: string) {
    setPicked(v)
    onPick(course, sittings.find((s) => String(s.examtillf_id) === v) ?? null)
  }

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-end gap-2">
        <div className="space-y-1">
          <Label htmlFor="daisy-code">Course code</Label>
          <Input
            id="daisy-code"
            placeholder="e.g. IDSV"
            value={code}
            onChange={(e) => setCode(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter') void search() }}
            disabled={disabled || loading}
            className="w-40"
          />
        </div>
        <div className="space-y-1">
          <Label htmlFor="daisy-semester">Semester</Label>
          <Input
            id="daisy-semester"
            placeholder="current"
            value={semester}
            onChange={(e) => setSemester(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter') void search() }}
            disabled={disabled || loading}
            className="w-32"
          />
        </div>
        <Button variant="secondary" onClick={() => { void search() }} disabled={disabled || loading}>
          {loading ? <Loader2 className="mr-1 h-4 w-4 animate-spin" /> : <Search className="mr-1 h-4 w-4" />}
          Find in Daisy
        </Button>
      </div>
      {courses.length > 1 && (
        <Select
          value={course ? String(course.momenttillf_id) : ''}
          onValueChange={(v) => {
            void chooseCourse(courses.find((c) => String(c.momenttillf_id) === v) ?? null)
          }}
          disabled={disabled || loading}
        >
          <SelectTrigger>
            <SelectValue placeholder="Choose the course offering" />
          </SelectTrigger>
          <SelectContent>
            {courses.map((c) => (
              <SelectItem key={c.momenttillf_id} value={String(c.momenttillf_id)}>
                {courseLabel(c)}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      )}
      {course && courses.length === 1 && (
        <p className="text-sm text-muted-foreground">{courseLabel(course)}</p>
      )}
      {sittings.length > 0 && (
        <Select value={picked} onValueChange={chooseSitting} disabled={disabled || loading}>
          <SelectTrigger>
            <SelectValue placeholder="Choose the sitting (tillfälle)" />
          </SelectTrigger>
          <SelectContent>
            {sittings.map((s) => (
              <SelectItem key={s.examtillf_id} value={String(s.examtillf_id)}>
                {sittingLabel(s)}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      )}
      {error && <Alert variant="destructive"><AlertDescription>{error}</AlertDescription></Alert>}
    </div>
  )
}

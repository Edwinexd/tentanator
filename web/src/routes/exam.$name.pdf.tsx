import { FileText, Upload, Printer, Scan } from 'lucide-react'
import { createFileRoute } from '@tanstack/react-router'
import { useCallback, useEffect, useState, type ChangeEvent } from 'react'
import { api, type ScanMatch } from '#/lib/api'
import { ExamNav } from '#/components/ExamNav'
import { ResultsPdfStatus } from '#/components/ResultsPdfStatus'
import { useResultsPdfJob } from '#/hooks/use-results-pdf-job'
import { PageShell } from '#/components/PageShell'
import { Button } from '#/components/ui/button'
import { Label } from '#/components/ui/label'
import {
  Card,
  CardHeader,
  CardTitle,
  CardDescription,
  CardContent,
  CardFooter,
} from '#/components/ui/card'
import { Alert, AlertDescription } from '#/components/ui/alert'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '#/components/ui/select'

export const Route = createFileRoute('/exam/$name/pdf')({ component: PdfView })

function PdfView() {
  const { name } = Route.useParams()
  const [scans, setScans] = useState<ScanMatch[]>([])
  const [scan, setScan] = useState('')
  const [info, setInfo] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [checking, setChecking] = useState(true)
  const [uploadStatus, setUploadStatus] = useState<string | null>(null)
  const pdf = useResultsPdfJob(name)
  const busy = pdf.running || checking || uploadStatus !== null

  const loadScans = useCallback(
    () => api.listExamScans(name).then((s) => { setScans(s); return s }),
    [name],
  )

  useEffect(() => {
    let active = true
    setChecking(true)
    api.listExamScans(name)
      .then((s) => { if (active) setScans(s) })
      .catch((err: Error) => { if (active) setError(`Could not check scans: ${err.message}`) })
      .finally(() => { if (active) setChecking(false) })
    return () => { active = false }
  }, [name])

  // Only scans whose decodable front-page count equals the student count may
  // supply cover pages; the rest are reported but not selectable.
  const eligible = scans.filter((s) => s.matches)
  const needed = scans[0]?.needed
  const hidden = scans.length - eligible.length

  async function onUpload(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0]
    if (!f) return
    setError(null)
    setInfo(null)
    setUploadStatus(`Uploading ${f.name}…`)
    try {
      const { filename } = await api.uploadScan(f)
      setUploadStatus(`Uploaded ${filename}. Checking cover barcodes; this can take several minutes…`)
      const refreshed = await loadScans()
      if (refreshed.find((s) => s.filename === filename)?.matches) {
        setScan(filename)
        setInfo(`${filename} is ready (${refreshed.find((s) => s.filename === filename)?.covers} cover IDs). Select “With cover pages” to generate the results PDF. Matching counts alone do not verify student IDs.`)
      } else {
        const got = refreshed.find((s) => s.filename === filename)?.covers
        setInfo(
          `Uploaded ${filename}, but its front-page count (${got ?? 'unknown'}) does not match ` +
            `the ${needed ?? '?'} students, so it can't be used for cover pages.`,
        )
      }
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setUploadStatus(null)
      e.target.value = ''
    }
  }

  function generate(withCover: boolean) {
    setInfo(null)
    // Cover pages are prepended when a scanned PDF is supplied to the
    // renderer; the "with cover" button opts into passing the scan.
    void pdf.start(withCover ? scan || undefined : undefined)
  }

  return (
    <PageShell>
      <ExamNav name={name} active="pdf" />
      <h1 className="text-2xl font-bold">Results PDF</h1>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-lg">
            <Printer className="h-5 w-5" />
            Generate answer sheets
          </CardTitle>
          <CardDescription>
            Render LaTeX answer sheets with student responses, marks, and grades
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="space-y-2">
            <Label>Scanned exam PDF (optional). When set, prepends cover pages matched by barcode.</Label>
            <Select value={scan} onValueChange={setScan} disabled={busy || eligible.length === 0}>
              <SelectTrigger>
                <SelectValue placeholder="No scan selected" />
              </SelectTrigger>
              <SelectContent>
                {eligible.map((f) => (
                  <SelectItem key={f.filename} value={f.filename}>
                    {f.filename} ({f.covers} front pages)
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            {checking ? (
              <p role="status" className="text-sm text-muted-foreground">
                Checking scan cover barcodes; this can take several minutes…
              </p>
            ) : eligible.length === 0 ? (
              <p className="text-sm text-muted-foreground">
                No scan matches this exam
                {needed !== undefined
                  ? ` (need ${needed} front page${needed === 1 ? '' : 's'}, one per student)`
                  : ''}
                . Only scans whose front-page count matches exactly are offered for cover pages.
              </p>
            ) : (
              hidden > 0 && (
                <p className="text-xs text-muted-foreground">
                  {hidden} scan{hidden === 1 ? '' : 's'} hidden (front-page count ≠ {needed}{' '}
                  student{needed === 1 ? '' : 's'}).
                </p>
              )
            )}
          </div>

          <div className="flex items-center gap-2 text-sm text-muted-foreground">
            <Upload className="h-4 w-4" />
            <span>Or upload a scan:</span>
            <input
              type="file"
              accept=".pdf"
              onChange={onUpload}
              disabled={busy}
              className="text-sm file:mr-2 file:rounded file:border-0 file:bg-primary file:px-3 file:py-1 file:text-xs file:text-primary-foreground"
            />
          </div>
          {uploadStatus && <p role="status" className="text-sm">{uploadStatus}</p>}
        </CardContent>
        <CardFooter className="flex-wrap gap-2">
          <Button disabled={busy} onClick={() => generate(false)}>
            <FileText className="mr-1 h-4 w-4" />
            {pdf.running ? 'Generating…' : 'Generate PDF without covers'}
          </Button>
          <Button
            disabled={busy || !scan}
            onClick={() => generate(true)}
            variant="secondary"
          >
            <Scan className="mr-1 h-4 w-4" />
            {pdf.running ? 'Generating…' : 'With cover pages'}
          </Button>
        </CardFooter>
      </Card>

      <ResultsPdfStatus job={pdf.job} onDownload={pdf.download} />
      {pdf.error && <Alert variant="destructive"><AlertDescription>{pdf.error}</AlertDescription></Alert>}

      {info && <Alert><AlertDescription>{info}</AlertDescription></Alert>}
      {error && <Alert variant="destructive"><AlertDescription>{error}</AlertDescription></Alert>}
    </PageShell>
  )
}

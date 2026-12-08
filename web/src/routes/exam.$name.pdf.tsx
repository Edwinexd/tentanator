import { FileText, Upload, Printer, Scan, ScanLine } from 'lucide-react'
import { createFileRoute } from '@tanstack/react-router'
import { useEffect, useState, type ChangeEvent } from 'react'
import { api } from '#/lib/api'
import { ExamNav } from '#/components/ExamNav'
import { CoverScanStatus } from '#/components/CoverScanStatus'
import { ResultsPdfStatus } from '#/components/ResultsPdfStatus'
import { useCoverStatus } from '#/hooks/use-cover-status'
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
  const [scans, setScans] = useState<string[]>([])
  const [error, setError] = useState<string | null>(null)
  const [uploadStatus, setUploadStatus] = useState<string | null>(null)
  const pdf = useResultsPdfJob(name)
  const cover = useCoverStatus(name)
  const uploading = uploadStatus !== null
  const linked = cover.status?.scanned_pdf ?? ''
  const ready = cover.status?.state === 'ready'

  useEffect(() => {
    let active = true
    api.listScans()
      .then((s) => { if (active) setScans(s) })
      .catch((err: Error) => { if (active) setError(`Could not list scans: ${err.message}`) })
    return () => { active = false }
  }, [name])

  async function onUpload(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0]
    if (!f) return
    setError(null)
    setUploadStatus(`Uploading ${f.name}…`)
    try {
      const { filename } = await api.uploadScan(f)
      setScans(await api.listScans())
      // Linking starts the id check; the status then reports `checking`.
      await cover.link(filename)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setUploadStatus(null)
      e.target.value = ''
    }
  }

  return (
    <PageShell>
      <ExamNav name={name} active="pdf" />
      <h1 className="text-2xl font-bold">Results PDF</h1>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-lg">
            <ScanLine className="h-5 w-5" />
            Daisy front pages
          </CardTitle>
          <CardDescription>
            Upload the scanned front pages as soon as they are available. Every cover ID is
            checked against the exam roster; only an exact match is used for cover pages.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {uploadStatus ? (
            <Alert><AlertDescription role="status">{uploadStatus}</AlertDescription></Alert>
          ) : (
            <CoverScanStatus name={name} status={cover.status} detailed />
          )}
          <div className="space-y-2">
            <Label>Linked scan</Label>
            <Select
              value={linked}
              onValueChange={(v) => { void cover.link(v) }}
              disabled={uploading || scans.length === 0}
            >
              <SelectTrigger>
                <SelectValue placeholder="No scan linked" />
              </SelectTrigger>
              <SelectContent>
                {scans.map((f) => (
                  <SelectItem key={f} value={f}>{f}</SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-sm text-muted-foreground">
            <Upload className="h-4 w-4" />
            <span>Upload a scan:</span>
            <input
              type="file"
              accept=".pdf"
              onChange={onUpload}
              disabled={uploading}
              className="text-sm file:mr-2 file:rounded file:border-0 file:bg-primary file:px-3 file:py-1 file:text-xs file:text-primary-foreground"
            />
            {linked && (
              <Button
                variant="ghost"
                size="sm"
                disabled={uploading}
                onClick={() => { void cover.link(null) }}
              >
                Unlink
              </Button>
            )}
          </div>
          {cover.error && <Alert variant="destructive"><AlertDescription>{cover.error}</AlertDescription></Alert>}
        </CardContent>
      </Card>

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
        <CardFooter className="flex-wrap gap-2">
          <Button disabled={pdf.running} onClick={() => { void pdf.start(undefined) }}>
            <FileText className="mr-1 h-4 w-4" />
            {pdf.running ? 'Generating…' : 'Generate PDF without covers'}
          </Button>
          <Button
            disabled={pdf.running || !ready}
            onClick={() => { void pdf.start(linked) }}
            variant="secondary"
            title={ready ? undefined : 'Needs a validated front-page scan'}
          >
            <Scan className="mr-1 h-4 w-4" />
            {pdf.running ? 'Generating…' : 'With cover pages'}
          </Button>
        </CardFooter>
      </Card>

      <ResultsPdfStatus job={pdf.job} onDownload={pdf.download} />
      {pdf.error && <Alert variant="destructive"><AlertDescription>{pdf.error}</AlertDescription></Alert>}
      {error && <Alert variant="destructive"><AlertDescription>{error}</AlertDescription></Alert>}
    </PageShell>
  )
}

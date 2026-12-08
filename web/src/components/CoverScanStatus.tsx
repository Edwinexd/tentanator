import { Link } from '@tanstack/react-router'
import { CheckCircle2, Loader2, ScanLine, TriangleAlert } from 'lucide-react'
import type { CoverStatus } from '#/lib/api'
import { Alert, AlertDescription } from '#/components/ui/alert'

function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? '' : 's'}`
}

/** One-line summary of the exam's front-page scan validation. */
export function coverSummary(s: CoverStatus): string {
  switch (s.state) {
    case 'missing':
      return s.error
        ? `Daisy front pages: ${s.error}. Upload the scan again.`
        : 'Daisy front pages not uploaded yet. Upload the scan as soon as it is available so student IDs can be checked early.'
    case 'checking':
      return `Checking front pages in ${s.scanned_pdf} against ${plural(s.roster_count, 'student')}; this can take several minutes…`
    case 'unavailable':
      return `Could not check front pages in ${s.scanned_pdf}: ${s.error ?? 'unknown error'}`
    case 'invalid':
      return (
        `Front pages in ${s.scanned_pdf} do not match the roster: ${s.cover_count ?? 0} covers for ` +
        `${plural(s.roster_count, 'student')}, ${s.missing_ids.length} missing, ` +
        `${s.unexpected_ids.length} unexpected.`
      )
    case 'ready':
      return `Front pages validated: ${s.scanned_pdf} has a cover for each of the ${plural(s.roster_count, 'student')}.`
  }
}

function IdList({ label, ids }: { label: string; ids: string[] }) {
  if (ids.length === 0) return null
  return (
    <div>
      <span className="font-medium">{label} ({ids.length}):</span>{' '}
      <span className="font-mono text-xs">{ids.join(', ')}</span>
    </div>
  )
}

/**
 * Front-page scan status. Compact (the persistent reminder on every exam tab)
 * links to the PDF tab; `detailed` also lists missing and unexpected IDs.
 */
export function CoverScanStatus({
  name,
  status,
  detailed = false,
}: {
  name: string
  status: CoverStatus | null
  detailed?: boolean
}) {
  if (!status) return null
  const bad = status.state === 'invalid' || status.state === 'unavailable'
  const Icon =
    status.state === 'checking' ? Loader2
      : status.state === 'ready' ? CheckCircle2
        : bad ? TriangleAlert
          : ScanLine
  return (
    <Alert variant={bad ? 'destructive' : 'default'}>
      <AlertDescription className="space-y-1">
        <div className="flex items-start gap-2">
          <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${status.state === 'checking' ? 'animate-spin' : ''}`} />
          <span>
            {coverSummary(status)}
            {!detailed && status.state !== 'ready' && (
              <>
                {' '}
                <Link to="/exam/$name/pdf" params={{ name }} className="underline">
                  {status.state === 'missing' ? 'Upload front pages' : 'Details'}
                </Link>
              </>
            )}
          </span>
        </div>
        {detailed && (
          <>
            <IdList label="Students without a cover" ids={status.missing_ids} />
            <IdList label="Covers not on the roster" ids={status.unexpected_ids} />
          </>
        )}
      </AlertDescription>
    </Alert>
  )
}

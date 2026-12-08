import { Link } from '@tanstack/react-router'
import { Button } from '#/components/ui/button'
import { CoverScanStatus } from '#/components/CoverScanStatus'
import { useCoverStatus } from '#/hooks/use-cover-status'

export type Tab = 'grade' | 'import' | 'scheme' | 'results' | 'review' | 'table' | 'pdf' | 'integration'

const tabs: { id: Tab; label: string; to: string }[] = [
  { id: 'grade', label: 'Grade', to: '/exam/$name' },
  { id: 'import', label: 'Import', to: '/exam/$name/import' },
  { id: 'scheme', label: 'Scheme', to: '/exam/$name/scheme' },
  { id: 'results', label: 'Results', to: '/exam/$name/results' },
  { id: 'review', label: 'Second pass', to: '/exam/$name/review' },
  { id: 'table', label: 'Table', to: '/exam/$name/table' },
  { id: 'pdf', label: 'PDF', to: '/exam/$name/pdf' },
  { id: 'integration', label: 'Integration', to: '/exam/$name/integration' },
]

export function ExamNav({ name, active }: { name: string; active: Tab }) {
  return (
    <>
      <ExamTabs name={name} active={active} />
      {/* The PDF and Integration tabs show the full front-page controls instead. */}
      {active !== 'pdf' && active !== 'integration' && <CoverReminder name={name} />}
    </>
  )
}

/** Persistent reminder until the exam's front-page scan validates. */
function CoverReminder({ name }: { name: string }) {
  const { status } = useCoverStatus(name)
  if (!status || status.state === 'ready') return null
  return <CoverScanStatus name={name} status={status} />
}

function ExamTabs({ name, active }: { name: string; active: Tab }) {
  return (
    <div className="space-y-2 border-b pb-2">
      <div className="flex items-center justify-between gap-2">
        <div className="truncate text-sm text-muted-foreground">
          Exam: <span className="font-semibold text-foreground">{name}</span>
        </div>
        <Link to="/">
          <Button variant="link" size="sm">← exams</Button>
        </Link>
      </div>
      <div className="flex gap-1">
        {tabs.map((t) => (
          <Link key={t.id} to={t.to} params={{ name }}>
            <Button
              variant={active === t.id ? 'default' : 'ghost'}
              size="sm"
            >
              {t.label}
            </Button>
          </Link>
        ))}
      </div>
    </div>
  )
}

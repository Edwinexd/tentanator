import { useCallback, useEffect, useState } from 'react'
import { api, type CoverStatus } from '#/lib/api'

const POLL_MS = 4000

/**
 * Validation status of the exam's linked Daisy front-page scan. The barcode
 * decode runs in the backend, so this polls while the state is `checking`.
 */
export function useCoverStatus(name: string) {
  const [status, setStatus] = useState<CoverStatus | null>(null)
  const [error, setError] = useState<string | null>(null)

  const refresh = useCallback(
    () =>
      api
        .coverScan(name)
        .then((s) => { setStatus(s); setError(null); return s })
        .catch((e: Error) => { setError(e.message); return null }),
    [name],
  )

  useEffect(() => { void refresh() }, [refresh])

  const checking = status?.state === 'checking'
  useEffect(() => {
    if (!checking) return
    const id = setInterval(() => { void refresh() }, POLL_MS)
    return () => clearInterval(id)
  }, [checking, refresh])

  const link = useCallback(
    async (scannedPdf: string | null) => {
      setError(null)
      try {
        setStatus(await api.setCoverScan(name, scannedPdf))
      } catch (e) {
        setError((e as Error).message)
      }
    },
    [name],
  )

  return { status, error, refresh, link }
}

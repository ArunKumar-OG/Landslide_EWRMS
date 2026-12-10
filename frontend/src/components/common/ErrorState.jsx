import { AlertTriangle } from 'lucide-react'

export default function ErrorState({ error, onRetry }) {
  return (
    <div role="alert" className="flex min-h-32 flex-col items-center justify-center gap-2 rounded-lg border border-bad/40 p-4 text-center">
      <AlertTriangle size={22} className="text-bad" aria-hidden="true" />
      <p className="text-sm font-medium">{error?.kind === 'invalid_input' ? 'Invalid input' : 'Request failed'}</p>
      <p className="max-w-sm text-xs text-muted">{error?.message}</p>
      {onRetry && (
        <button type="button" onClick={onRetry} className="btn">Retry</button>
      )}
    </div>
  )
}

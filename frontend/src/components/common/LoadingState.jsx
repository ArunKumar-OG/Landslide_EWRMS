import { Loader2 } from 'lucide-react'

export default function LoadingState({ label = 'Loading…' }) {
  return (
    <div role="status" className="flex min-h-32 items-center justify-center gap-2 text-sm text-muted">
      <Loader2 size={18} className="animate-spin" aria-hidden="true" /> {label}
    </div>
  )
}

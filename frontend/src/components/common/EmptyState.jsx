import { Inbox } from 'lucide-react'

export default function EmptyState({ title, message, icon: Icon = Inbox, className = '' }) {
  return (
    <div className={`flex min-h-32 flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-line p-4 text-center ${className}`}>
      <Icon size={22} className="text-muted" aria-hidden="true" />
      <p className="text-sm font-medium">{title}</p>
      {message && <p className="max-w-sm text-xs text-muted">{message}</p>}
    </div>
  )
}

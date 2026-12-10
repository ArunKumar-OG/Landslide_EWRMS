const TONES = {
  green: 'border-ok/40 text-ok',
  yellow: 'border-warn/40 text-warn',
  red: 'border-bad/40 text-bad',
  blue: 'border-info/40 text-info',
  neutral: 'border-line text-muted',
}

export default function StatusBadge({ tone = 'neutral', children }) {
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${TONES[tone] || TONES.neutral}`}>
      <span className="h-1.5 w-1.5 rounded-full bg-current" aria-hidden="true" />
      {children}
    </span>
  )
}

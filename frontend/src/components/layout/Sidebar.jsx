import { Mountain, X } from 'lucide-react'
import { version } from '../../../package.json'
import { BackendStatus, IotStatus } from '../dashboard/ConnectionStatus'

export default function Sidebar({ pages, current, onNavigate, onClose }) {
  return (
    <div className="flex h-full w-64 flex-col border-r border-line bg-side">
      <div className="flex items-center gap-3 p-4">
        <Mountain className="shrink-0 text-info" size={28} aria-hidden="true" />
        <div>
          <p className="text-sm font-bold tracking-wide">LANDSLIDE WATCH</p>
          <p className="text-xs text-muted">Early Warning System</p>
        </div>
        {onClose && (
          <button type="button" onClick={onClose} className="btn ml-auto" aria-label="Close navigation"><X size={16} /></button>
        )}
      </div>
      <nav aria-label="Main" className="flex-1 space-y-1 overflow-y-auto px-2">
        {pages.map(({ id, label, icon: Icon }) => (
          <a key={id} href={`#${id}`} onClick={onNavigate} aria-current={current === id ? 'page' : undefined}
            className={`flex min-h-11 items-center gap-3 rounded-lg border-l-2 px-3 text-sm ${current === id ? 'border-info bg-info/10 text-info' : 'border-transparent text-muted hover:bg-card hover:text-ink'}`}>
            <Icon size={18} aria-hidden="true" />{label}
          </a>
        ))}
      </nav>
      <div className="space-y-2 border-t border-line p-4">
        <BackendStatus />
        <br />
        <IotStatus />
        <p className="text-xs text-muted">Version {version}</p>
      </div>
    </div>
  )
}

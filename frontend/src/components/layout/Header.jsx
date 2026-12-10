import { useState } from 'react'
import { Bell, Menu } from 'lucide-react'
import { useData } from '../../hooks/useData'
import { REGION_NAME } from '../../utils/config'
import StatusBadge from '../common/StatusBadge'
import { BackendStatus } from '../dashboard/ConnectionStatus'

export default function Header({ page, onMenu }) {
  const { health, resources, dataMode } = useData()
  const [open, setOpen] = useState(false)

  const pending = Object.values(resources).filter((r) => r.status === 'not_connected').length
  const failed = Object.values(resources).filter((r) => r.status === 'error').length
  const notices = [
    health.status === 'disconnected' && `Backend disconnected: ${health.error.message}`,
    failed > 0 && `${failed} data request(s) failed.`,
    pending > 0 && `${pending} data source(s) not yet provided by the backend.`,
  ].filter(Boolean)

  return (
    <header className="border-b border-line bg-side px-4 py-3 sm:px-6">
      <div className="flex items-start gap-3">
        <button type="button" onClick={onMenu} className="btn lg:hidden" aria-label="Open navigation"><Menu size={18} /></button>
        <div className="min-w-0 flex-1">
          <h1 className="text-lg font-semibold sm:text-xl">{page.title ?? page.label}</h1>
          <p className="text-xs text-muted sm:text-sm">{page.subtitle}</p>
        </div>
        <div className="relative" onKeyDown={(e) => e.key === 'Escape' && setOpen(false)}>
          <button type="button" className="btn" onClick={() => setOpen((o) => !o)} aria-expanded={open}
            aria-label={`System notices (${notices.length})`}>
            <Bell size={18} />{notices.length > 0 && <span className="text-xs">{notices.length}</span>}
          </button>
          {open && (
            <div className="absolute right-0 z-20 mt-2 w-72 rounded-lg border border-line bg-card p-3 text-xs">
              <p className="mb-2 font-semibold">System notices</p>
              {notices.length
                ? <ul className="space-y-2 text-muted">{notices.map((n) => <li key={n}>{n}</li>)}</ul>
                : <p className="text-muted">No system notices.</p>}
              <p className="mt-2 text-muted">These are application notices, not landslide alerts.</p>
            </div>
          )}
        </div>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <StatusBadge tone="blue">Region: {REGION_NAME}</StatusBadge>
        <BackendStatus />
        <StatusBadge tone={dataMode === 'Live' ? 'green' : 'yellow'}>Data mode: {dataMode}</StatusBadge>
      </div>
    </header>
  )
}

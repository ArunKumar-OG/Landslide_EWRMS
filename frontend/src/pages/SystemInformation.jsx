import { Info, Plug, TriangleAlert } from 'lucide-react'
import { version } from '../../package.json'
import { useData } from '../hooks/useData'
import { api, ENDPOINTS } from '../services/api'
import { time } from '../utils/format'
import Card from '../components/common/Card'
import { Fields } from '../components/common/Field'

export default function SystemInformation() {
  const { health, refresh } = useData()
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card title="Connection" icon={Plug} action={<button type="button" className="btn" onClick={refresh}>Check now</button>}>
        <Fields items={[
          ['API base URL', api.baseUrl],
          ['Backend', health.status],
          ['Last health check', time(health.checkedAt)],
          ['Last error', health.error?.message ?? 'None'],
          ['Application version', version],
        ]} />
      </Card>
      <Card title="API endpoints" icon={Info}>
        <Fields items={Object.entries(ENDPOINTS).map(([k, path]) => [k, path ? `GET ${path}` : 'Not implemented'])} />
      </Card>
      <Card title="About this prototype" icon={TriangleAlert} className="lg:col-span-2">
        <p className="text-sm text-muted">Landslide Watch is a research prototype and demonstration system. It is not an operational landslide warning system or a validated emergency response platform. Do not use it for safety decisions.</p>
      </Card>
    </div>
  )
}

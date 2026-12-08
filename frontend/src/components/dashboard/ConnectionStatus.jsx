import { useData } from '../../hooks/useData'
import StatusBadge from '../common/StatusBadge'

const BACKEND = {
  checking: ['neutral', 'Checking…'],
  connected: ['green', 'Connected'],
  disconnected: ['red', 'Disconnected'],
}

export function BackendStatus() {
  const { health } = useData()
  const [tone, label] = BACKEND[health.status]
  return <StatusBadge tone={tone}>Backend: {label}</StatusBadge>
}

export function IotStatus() {
  const { resources } = useData()
  const count = resources.sensors.data?.connectedCount ?? 0
  return <StatusBadge tone={count > 0 ? 'green' : 'neutral'}>IoT: {count > 0 ? 'Connected' : 'Not connected'}</StatusBadge>
}

import { useData } from '../../hooks/useData'
import EmptyState from './EmptyState'
import ErrorState from './ErrorState'
import LoadingState from './LoadingState'

/** Renders loading / error / empty states for a resource, or children(data) when ready. */
export default function ResourceView({ resource, emptyTitle, children }) {
  const { refresh, health } = useData()
  if (resource.status === 'ready') return children(resource.data)
  if (resource.status === 'loading') return <LoadingState />
  if (resource.status === 'error') return <ErrorState error={resource.error} onRetry={refresh} />
  const message =
    health.status === 'disconnected' ? 'The backend is disconnected.'
      : resource.status === 'not_connected' ? 'The backend does not provide this data yet.'
        : 'The backend returned no usable data.'
  return <EmptyState title={emptyTitle} message={message} />
}

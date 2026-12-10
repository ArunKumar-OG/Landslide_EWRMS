import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { api, ENDPOINTS } from '../services/api'
import { adapters } from '../services/adapters'

const HEALTH_INTERVAL_MS = 15000

const LOADERS = {
  staticPrediction: api.getStaticPrediction,
  dynamicPrediction: api.getDynamicPrediction,
  combinedScreening: api.getCombinedScreening,
  geoData: api.getGeoData,
  weather: api.getWeather,
  sensors: api.getSensorReadings,
  analytics: api.getModelAnalytics,
}

/** status: 'not_connected' (no endpoint) | 'offline' | 'loading' | 'ready' | 'empty' | 'error' */
const idle = (key) => ({ status: ENDPOINTS[key] ? 'loading' : 'not_connected', data: null, error: null })

const DataContext = createContext(null)

export function DataProvider({ children }) {
  const [health, setHealth] = useState({ status: 'checking', error: null, checkedAt: null })
  const [resources, setResources] = useState(() =>
    Object.fromEntries(Object.keys(LOADERS).map((k) => [k, idle(k)])),
  )
  const [demo, setDemo] = useState({
  result: null,
  loading: false,
  error: null,
})

  // Keep the previous object when nothing changed, so open map popups survive polling.
  const set = (key, value) =>
    setResources((r) =>
      r[key].status === value.status && JSON.stringify(r[key].data) === JSON.stringify(value.data) && !value.error
        ? r
        : { ...r, [key]: value },
    )

  const refresh = useCallback(async () => {
    try {
      await api.getHealth()
      setHealth({ status: 'connected', error: null, checkedAt: new Date() })
    } catch (error) {
      setHealth({ status: 'disconnected', error, checkedAt: new Date() })
      // Drop old results so stale values are never shown as current.
      setResources((r) =>
        Object.fromEntries(
          Object.keys(r).map((k) => [k, ENDPOINTS[k] ? { status: 'offline', data: null, error: null } : idle(k)]),
        ),
      )
      return
    }
    await Promise.all(
      Object.keys(LOADERS)
        .filter((key) => ENDPOINTS[key])
        .map(async (key) => {
          try {
            const data = adapters[key](await LOADERS[key]())
            set(key, { status: data ? 'ready' : 'empty', data, error: null })
          } catch (error) {
            set(key, { status: 'error', data: null, error })
          }
        }),
    )
  }, [])

  useEffect(() => {
    let timer
    let stopped = false
    const loop = async () => {
      await refresh()
      if (!stopped) timer = setTimeout(loop, HEALTH_INTERVAL_MS)
    }
    loop()
    return () => {
      stopped = true
      clearTimeout(timer)
    }
  }, [refresh])

  const [selectedLocation, setSelectedLocation] = useState(null)
  const dataMode = Object.values(resources).some((r) => r.status === 'ready') ? 'Live' : 'Demo'

    return (
    <DataContext.Provider
      value={{
        health,
        resources,
        dataMode,
        refresh,
        selectedLocation,
        setSelectedLocation,
        demo,
        setDemo,
      }}
    >
      {children}
    </DataContext.Provider>
  )
}

export const useData = () => useContext(DataContext)

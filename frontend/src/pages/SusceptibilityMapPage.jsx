import { Map, MapPin } from 'lucide-react'
import { useData } from '../hooks/useData'
import { coords, time } from '../utils/format'
import Card from '../components/common/Card'
import EmptyState from '../components/common/EmptyState'
import { Fields } from '../components/common/Field'
import SusceptibilityMap from '../components/maps/SusceptibilityMap'

export default function SusceptibilityMapPage() {
  const { selectedLocation, resources } = useData()
  const geo = resources.geoData.data
  return (
    <div className="grid gap-4 xl:grid-cols-4">
      <Card title="Map" icon={Map} className="xl:col-span-3"><SusceptibilityMap heightClass="h-[65vh]" /></Card>
      <Card title="Selected location" icon={MapPin} className="self-start">
        {selectedLocation ? (
          <Fields items={[
            ['Coordinates', coords(selectedLocation)],
            // Point queries need a backend endpoint; values are never interpolated here.
            ['Model output', 'Not available'],
            ['Data source', geo?.source ?? 'Not connected'],
            ['Map data updated', time(geo?.updatedAt)],
          ]} />
        ) : <EmptyState title="No location selected" message="Click the map or search for coordinates." />}
      </Card>
    </div>
  )
}

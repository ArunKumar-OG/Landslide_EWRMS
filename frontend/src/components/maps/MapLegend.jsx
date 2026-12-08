export default function MapLegend({ zones }) {
  const base = [
    ['Region boundary', '#38BDF8'],
    ['Landslide inventory', '#F97316'],
    ['Monitoring station', '#A78BFA'],
    ['Selected location', '#E2E8F0'],
  ]
  const items = [...base, ...(zones ?? []).map((z) => [z.label, z.color])]
  return (
    <div className="mt-3 text-xs">
      <ul aria-label="Map legend" className="flex flex-wrap gap-x-4 gap-y-1">
        {items.map(([label, color]) => (
          <li key={label} className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full" style={{ background: color }} aria-hidden="true" />{label}
          </li>
        ))}
      </ul>
      {!zones?.length && <p className="mt-1 text-muted">Susceptibility zones: no model output connected.</p>}
    </div>
  )
}

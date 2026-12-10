export const DASH = '—'
export const show = (v) => (v === null || v === undefined || v === '' ? DASH : String(v))
export const withUnit = (v, unit) => (show(v) === DASH ? DASH : unit ? `${v} ${unit}` : String(v))
export const time = (v) => {
  if (!v) return DASH
  const d = new Date(v)
  return Number.isNaN(d.getTime()) ? String(v) : d.toLocaleString()
}
export const coords = (p) => (p ? `${p.lat.toFixed(5)}, ${p.lng.toFixed(5)}` : DASH)

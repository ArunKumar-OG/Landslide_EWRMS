const env = import.meta.env
const center = (env.VITE_MAP_CENTER || '').split(',').map(Number)
const hasCenter = env.VITE_MAP_CENTER && center.length === 2 && center.every(Number.isFinite)

export const REGION_NAME = env.VITE_REGION_NAME || 'No region selected'
export const MAP_CENTER = hasCenter ? center : [20, 0]
export const MAP_ZOOM = Number(env.VITE_MAP_ZOOM) || (hasCenter ? 10 : 2)

/**
 * Colour for each category label emitted by the EXISTING decision engine.
 * Deliberately empty: fill in with the engine's exact labels, e.g. { LABEL: 'green' }.
 * Unlisted categories render in a neutral colour (the text label is always shown).
 */
export const CATEGORY_TONES = {}

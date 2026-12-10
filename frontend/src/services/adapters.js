/**
 * Adapters translate a raw backend response into the shape the UI renders.
 * They return null until the real response format is known, so nothing is guessed.
 * Pass values through as returned. Do not threshold, combine or rescale them here.
 *
 * UI shapes (every field optional; missing fields display as an em dash):
 *
 * staticPrediction  { modelName, modelStatus, output, unit, interpretation, location,
 *                     inputs: [{ label, value, unit }], updatedAt, source }
 * dynamicPrediction { modelName, modelStatus, output, unit, interpretation, location,
 *                     inputs: [...], rainfall: [{ label, value, unit }], updatedAt, source }
 * combinedScreening { result, category, engineStatus, engineVersion, inputValidation,
 *                     staticResult, dynamicResult, updatedAt, source }
 * geoData           { boundary, inventory, susceptibility, stations (GeoJSON FeatureCollections;
 *                     feature.properties.name is searchable, properties.color styles zones),
 *                     legend: [{ label, color }], updatedAt, source }
 * weather           { region, current: [{ label, value, unit }], currentRainfall (mm),
 *                     hourly: [{ time, mm }], daily: [{ time, mm }],
 *                     antecedent: [{ window, mm }], timeWindow, updatedAt, source }
 * sensors           { deviceId, deviceStatus, connectedCount, errors: [string],
 *                     soilMoisture / tilt / temperature: { value, unit, interpretation },
 *                     history: { soilMoisture / tilt: [{ time, value }] }, updatedAt, source }
 * analytics         { models: [{ name, splits: [{ split: 'Training'|'Validation'|'Test', size,
 *                     accuracy, precision, recall, f1, rocAuc,
 *                     confusionMatrix: { labels: [], values: [[]] } }] }], updatedAt, source }
 */
const pending = () => null

export const adapters = {
  staticPrediction: pending,
  dynamicPrediction: pending,
  combinedScreening: pending,
  geoData: pending,
  weather: pending,
  sensors: pending,
  analytics: pending,
}

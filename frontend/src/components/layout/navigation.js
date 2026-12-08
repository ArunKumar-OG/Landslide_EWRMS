import { Activity, BarChart3, BrainCircuit, CloudRain, Info, LayoutDashboard, Map } from 'lucide-react'
import Overview from '../../pages/Overview'
import SusceptibilityMapPage from '../../pages/SusceptibilityMapPage'
import ModelPredictions from '../../pages/ModelPredictions'
import SensorMonitoring from '../../pages/SensorMonitoring'
import WeatherMonitoring from '../../pages/WeatherMonitoring'
import ModelAnalytics from '../../pages/ModelAnalytics'
import SystemInformation from '../../pages/SystemInformation'

export const PAGES = [
  { id: 'overview', label: 'Overview', title: 'Monitoring Overview', subtitle: 'Landslide monitoring and screening dashboard', icon: LayoutDashboard, component: Overview },
  { id: 'map', label: 'Susceptibility Map', subtitle: 'Geographical layers and location inspection', icon: Map, component: SusceptibilityMapPage },
  { id: 'predictions', label: 'Model Predictions', subtitle: 'Static, dynamic and combined outputs', icon: BrainCircuit, component: ModelPredictions },
  { id: 'sensors', label: 'Sensor Monitoring', subtitle: 'ESP32 device and sensor readings (read-only)', icon: Activity, component: SensorMonitoring },
  { id: 'weather', label: 'Weather Monitoring', subtitle: 'Rainfall and weather supplied by the backend', icon: CloudRain, component: WeatherMonitoring },
  { id: 'analytics', label: 'Model Analytics', subtitle: 'Evaluation results by data split', icon: BarChart3, component: ModelAnalytics },
  { id: 'system', label: 'System Information', subtitle: 'Connection and project details', icon: Info, component: SystemInformation },
]

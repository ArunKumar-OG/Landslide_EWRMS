from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class RootResponse(BaseModel):
    project: str
    version: str
    status: Literal["running"]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    timestamp: datetime


class IntegrationStatus(BaseModel):
    mode: Literal["prototype"] = "prototype"
    decision_demo_script_present: bool
    static_model_connected: Literal[False] = False
    dynamic_model_connected: Literal[False] = False
    decision_engine_connected: Literal[False] = False
    weather_connected: Literal[False] = False
    sensors_connected: Literal[False] = False
    operational_warning_supported: Literal[False] = False
    hardware_control_supported: Literal[False] = False

import copy
import json
import subprocess
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.api.prediction import router
from backend.services.model_service import run_model_demo

# Fixture from the successful synthetic CLI output; not a new inference.
SAMPLE = {
    'status': 'PASS_V1_DECISION_DEMO', 'rules_version': 'v1_demo_rules_1',
    'input_kind': 'SYNTHETIC_DEMO_NOT_A_REAL_SITE',
    'static': {'susceptibility_score': 0.1334442362896432, 'screening_threshold': .35, 'screening_class': 0},
    'dynamic': {'research_event_proxy_score': .8709144577986326, 'experimental_threshold': .36694783185719454,
                'experimental_proxy_class': 1, 'operational_approval': False},
    'display_state': 'WEATHER_ONLY_FLAGGED', 'demo_color': 'YELLOW',
    'fusion_performed': False, 'operational_approval': False, 'alert_state': None,
    'hardware_command': None, 'model_fits': 0,
}

app = FastAPI()
app.include_router(router)
client = TestClient(app)


def test_demo_success():
    with patch('backend.services.model_service.subprocess.run') as run:
        run.return_value.stdout = json.dumps(SAMPLE)
        r = client.get('/api/v1/demo/screening')
        assert r.status_code == 200 and r.json() == SAMPLE
        assert r.headers['cache-control'] == 'no-store'
        assert run.call_args.args[0][-1] == '--demo'


@pytest.mark.parametrize('field,value', [('status','DEMO_UNAVAILABLE'), ('hardware_command','ON'), ('operational_approval',True), ('model_fits',1)])
def test_reject_unsafe_or_failed_response(field,value):
    sample = copy.deepcopy(SAMPLE)
    sample[field] = value
    with patch('backend.services.model_service.subprocess.run') as run:
        run.return_value.stdout = json.dumps(sample)
        assert client.get('/api/v1/demo/screening').status_code == 503


def test_timeout():
    with patch('backend.services.model_service.subprocess.run', side_effect=subprocess.TimeoutExpired('demo',90)):
        assert client.get('/api/v1/demo/screening').status_code == 504


def test_invalid_json():
    with patch('backend.services.model_service.subprocess.run') as run:
        run.return_value.stdout = 'not JSON'
        assert client.get('/api/v1/demo/screening').status_code == 503

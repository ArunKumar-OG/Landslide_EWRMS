"""Run the frozen synthetic demo without modifying models or decision rules."""
import json
import math
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def validate_demo(data):
    if not isinstance(data, dict):
        raise ValueError('Expected a JSON object')
    if (data.get('status') != 'PASS_V1_DECISION_DEMO'
        or data.get('input_kind') != 'SYNTHETIC_DEMO_NOT_A_REAL_SITE'
        or data.get('operational_approval') is not False
        or data.get('fusion_performed') is not False
        or 'alert_state' not in data or data['alert_state'] is not None
        or 'hardware_command' not in data or data['hardware_command'] is not None
        or type(data.get('model_fits')) is not int or data['model_fits'] != 0):
        raise ValueError('Demo contract failed')
    for name, score, threshold, label in (
        ('static', 'susceptibility_score', 'screening_threshold', 'screening_class'),
        ('dynamic', 'research_event_proxy_score', 'experimental_threshold', 'experimental_proxy_class'),
    ):
        model = data.get(name)
        if not isinstance(model, dict):
            raise ValueError('Missing model output')
        for field in (score, threshold):
            value = model.get(field)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Invalid model score or threshold')
        if type(model.get(label)) is not int or model[label] not in (0, 1):
            raise ValueError('Invalid screening class')
    if data['dynamic'].get('operational_approval') is not False:
        raise ValueError('Invalid dynamic approval')
    if data.get('display_state') not in ('NEITHER_FLAGGED', 'STATIC_ONLY_FLAGGED', 'WEATHER_ONLY_FLAGGED', 'BOTH_FLAGGED'):
        raise ValueError('Invalid demo state')
    if data.get('demo_color') not in ('GREEN', 'YELLOW', 'RED'):
        raise ValueError('Invalid demo color')
    return data


def run_model_demo():
    completed = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / 'scripts' / 'run_v1_decision_demo.py'), '--demo'],
        cwd=PROJECT_ROOT, capture_output=True, text=True, encoding='utf-8',
        timeout=90, check=True,
    )
    return validate_demo(json.loads(completed.stdout))

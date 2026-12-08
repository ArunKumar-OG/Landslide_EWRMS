"""Offline research demonstration of the V1 screening-class decision table.
No live input, sensor thresholds, GPIO commands, model fitting or public alerts.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import types

ADAPTER_SHA256 = 'ef0f23e88e3058ac31ed8e20b6e8d6c2efef6e19a0ea4a5e89a3c9aa72fd472d'
STATIC_THRESHOLD = 0.35
DYNAMIC_THRESHOLD = 0.36694783185719454
RULES = {(0, 0): ('NEITHER_FLAGGED', 'GREEN'),
         (0, 1): ('WEATHER_ONLY_FLAGGED', 'YELLOW'),
         (1, 0): ('STATIC_ONLY_FLAGGED', 'YELLOW'),
         (1, 1): ('BOTH_FLAGGED', 'RED')}
NOTICE = 'Illustrative display only; not a risk level, safety decision or public warning.'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def screening_class(section, version, score_key, threshold_key, class_key, threshold, scope):
    require(isinstance(section, dict), f'{version}: missing result')
    require(section.get('model_version') == version and section.get('scope') == scope,
            f'{version}: version/scope mismatch')
    score = section.get(score_key)
    cutoff = section.get(threshold_key)
    cls = section.get(class_key)
    require(type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1,
            f'{version}: invalid score')
    require(type(cutoff) in (int, float) and cutoff == threshold, f'{version}: threshold mismatch')
    require(type(cls) is int and cls == int(score >= threshold), f'{version}: inconsistent class')
    return cls


def unavailable(reason):
    return {'status': 'DEMO_UNAVAILABLE', 'reason': reason, 'display_state': 'UNAVAILABLE',
            'demo_color': None, 'operational_approval': False, 'alert_state': None,
            'hardware_command': None, 'sensor_status': 'NOT_CONNECTED', 'model_fits': 0,
            'warning': NOTICE}


def decide(result):
    """Interpret only explicitly synthetic demonstrations; fail closed otherwise."""
    try:
        require(isinstance(result, dict) and result.get('status') == 'PASS_V1_RESEARCH_INFERENCE',
                'Inference unavailable')
        require(result.get('input_kind') == 'SYNTHETIC_DEMO_NOT_A_REAL_SITE', 'Only synthetic demo inputs accepted')
        require(result.get('operational_approval') is False and result.get('fusion_performed') is False
                and 'alert_state' in result and result['alert_state'] is None
                and result.get('location_time_and_input_provenance_verified') is False
                and type(result.get('model_fits')) is int and result['model_fits'] == 0,
                'Unexpected inference safety contract')
        s = result.get('static'); d = result.get('dynamic')
        sc = screening_class(s, 'static_v1', 'susceptibility_score', 'screening_threshold',
                             'screening_class', STATIC_THRESHOLD, 'STATIC_SUSCEPTIBILITY_SCREENING_ONLY')
        dc = screening_class(d, 'dynamic_v1', 'research_event_proxy_score', 'experimental_threshold',
                             'experimental_proxy_class', DYNAMIC_THRESHOLD,
                             'RETROSPECTIVE_REPORTED_EVENT_PROXY_NOT_OPERATIONAL')
        require(s.get('unseen_category') is False and d.get('operational_approval') is False,
                'Unsupported static category or dynamic approval contract')
        state, color = RULES[sc, dc]
        return {'status': 'PASS_V1_DECISION_DEMO', 'rules_version': 'v1_demo_rules_1',
                'input_kind': result['input_kind'], 'static': s, 'dynamic': d,
                'display_state': state, 'demo_color': color, 'sensor_status': 'NOT_CONNECTED',
                'fusion_performed': False, 'operational_approval': False, 'alert_state': None,
                'hardware_command': None, 'model_fits': 0, 'warning': NOTICE}
    except (ValueError, OverflowError) as exc:
        return unavailable(str(exc))


def fixture(sc, dc):
    return {'status': 'PASS_V1_RESEARCH_INFERENCE', 'input_kind': 'SYNTHETIC_DEMO_NOT_A_REAL_SITE',
            'static': {'model_version': 'static_v1', 'scope': 'STATIC_SUSCEPTIBILITY_SCREENING_ONLY',
                       'susceptibility_score': 0.6 if sc else 0.1, 'screening_threshold': STATIC_THRESHOLD,
                       'screening_class': sc, 'unseen_category': False},
            'dynamic': {'model_version': 'dynamic_v1', 'scope': 'RETROSPECTIVE_REPORTED_EVENT_PROXY_NOT_OPERATIONAL',
                        'research_event_proxy_score': 0.8 if dc else 0.1, 'experimental_threshold': DYNAMIC_THRESHOLD,
                        'experimental_proxy_class': dc, 'operational_approval': False},
            'operational_approval': False, 'fusion_performed': False, 'alert_state': None,
            'location_time_and_input_provenance_verified': False, 'model_fits': 0}


def self_test():
    from copy import deepcopy
    for pair, (state, color) in RULES.items():
        out = decide(fixture(*pair))
        assert (out['display_state'], out['demo_color']) == (state, color)
        assert out['alert_state'] is None and out['hardware_command'] is None
    p = fixture(1, 1)
    p['static']['susceptibility_score'] = STATIC_THRESHOLD
    p['dynamic']['research_event_proxy_score'] = DYNAMIC_THRESHOLD
    assert decide(p)['display_state'] == 'BOTH_FLAGGED'
    for path, value in [(('status',), 'INFERENCE_UNAVAILABLE'), (('input_kind',), 'REAL'),
                        (('operational_approval',), True), (('fusion_performed',), True),
                        (('alert_state',), 'WARNING'), (('model_fits',), 1),
                        (('static',), None), (('dynamic',), []),
                        (('static', 'unseen_category'), True), (('static', 'screening_class'), True),
                        (('static', 'screening_class'), 0), (('static', 'screening_threshold'), .4),
                        (('dynamic', 'research_event_proxy_score'), float('nan')),
                        (('dynamic', 'research_event_proxy_score'), float('inf')),
                        (('dynamic', 'research_event_proxy_score'), 1.1),
                        (('dynamic', 'scope'), 'LIVE'), (('dynamic', 'operational_approval'), True)]:
        x = deepcopy(p); node = x
        for key in path[:-1]: node = node[key]
        node[path[-1]] = value
        out = decide(x)
        assert out['status'] == 'DEMO_UNAVAILABLE' and out['demo_color'] is None
        assert out['hardware_command'] is None and out['alert_state'] is None
    assert decide(None)['status'] == 'DEMO_UNAVAILABLE'
    x = fixture(0, 0); del x['alert_state']
    assert decide(x)['status'] == 'DEMO_UNAVAILABLE'
    print('Four screening combinations, threshold equality, invalid-input rejection and no-alert/no-hardware contract: PASS')


def load_adapter(path):
    src = path.read_bytes()
    require(hashlib.sha256(src).hexdigest() == ADAPTER_SHA256,
            'Inference adapter hash mismatch; keep the original run_v1_inference.py unchanged')
    module = types.ModuleType('_verified_v1_adapter'); module.__file__ = str(path)
    exec(compile(src, str(path), 'exec'), module.__dict__)
    return module


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--self-test', action='store_true')
    group.add_argument('--matrix', action='store_true')
    group.add_argument('--demo', action='store_true')
    args = ap.parse_args()
    if args.self_test:
        self_test(); return 0
    if args.matrix:
        cases = []
        for sc, dc in RULES:
            out = decide(fixture(sc, dc))
            cases.append({'static_class': sc, 'dynamic_class': dc,
                          'display_state': out['display_state'], 'demo_color': out['demo_color']})
        cases.append({'static_class': None, 'dynamic_class': None, 'display_state': 'UNAVAILABLE', 'demo_color': None})
        print(json.dumps({'status': 'PASS_SYNTHETIC_RULE_MATRIX', 'cases': cases,
                          'alert_state': None, 'hardware_command': None, 'model_fits': 0,
                          'operational_approval': False, 'warning': NOTICE}, indent=2)); return 0
    try:
        root = args.root.resolve()
        adapter = load_adapter(root / 'scripts' / 'run_v1_inference.py')
        model = adapter.V1Inference(root)
        result = model.predict({'static_features': adapter.DEMO_STATIC, 'dynamic_features': model.example},
                               'SYNTHETIC_DEMO_NOT_A_REAL_SITE')
        out = decide(result)
    except Exception as exc:
        out = unavailable(str(exc))
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0 if out['status'] == 'PASS_V1_DECISION_DEMO' else 1


if __name__ == '__main__':
    sys.exit(main())

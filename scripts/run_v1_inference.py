"""Offline V1 research inference adapter. No fitting, live data or alert decisions.
Run from the existing trusted Landslide_ML project with its frozen environment.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
import tempfile
import types
from pathlib import Path

STATIC = 'models/static'
DYNAMIC = 'data/processed/dynamic/dynamic_research_export_v1'
PINS = {
    f'{STATIC}/susceptibility_model.joblib': '4fba15427016cb8ffbdac5ee0fb178e28dc34025aa2308483f3f5a393085eb61',
    f'{STATIC}/model_schema.json': '03ed67af001bcf1d50e63f85989eeb13d6dc5a03be8468ea422a358c6907786d',
    f'{STATIC}/predict_static.py': '0862037dac785663d3d6c0e0670acd74e068db3a70c7f4cc75670ce56c29328d',
    f'{DYNAMIC}/dynamic_research_model.json': '574bb3e9d67e6cab758305ff20f32c7c483a6dd892abdc05838a06ac7fccc7f2',
    f'{DYNAMIC}/dynamic_research_inference.py': 'b0b518b77ba64c8c22f58a99c9264d1d2a559cc34446d83250c2a1d23474779f',
    f'{DYNAMIC}/sample_features.json': 'ba5b57dfb575aa39aede1413c4b3239238dddec89f0d27d8164e67d2b4e7e21a',
    f'{DYNAMIC}/sample_result.json': '7b9be2fe293ae2314fd52e8aac18e5c3f4bbcd6758b62fdd749b1f08a37e4685',
}
RUNTIME = {'python':'3.14.4','scikit-learn':'1.9.1','numpy':'2.4.6','pandas':'3.1.0','joblib':'1.6.0'}
STATIC_FIELDS = ('elevation','slope','aspect','plan_curvature','profile_curvature',
                 'tangential_curvature','tri','tpi','log_upa','hand','hydro_slope',
                 'twi','log_spi','distance_upa_5km2','lithology','landcover')
DYNAMIC_FIELDS = ('rain_sum_1d_mm','rain_sum_3d_mm','rain_sum_7d_mm',
                  'rain_sum_14d_mm','rain_sum_30d_mm','swvl1_latest',
                  'swvl1_change_7d','swvl2_latest','swvl2_change_7d')
STATIC_THRESHOLD = 0.35
DYNAMIC_THRESHOLD = 0.36694783185719454
DEMO_STATIC = dict(zip(STATIC_FIELDS, [1200.,32.,135.,0.001,-0.001,0.0005,12.,-2.,
                                      8.,25.,12.,6.,4.,350.,5,10]))
NOTICE = 'Research scores only. No calibrated landslide probability, warning, or safety decision.'

def require(ok, message):
    if not ok:
        raise ValueError(message)

def checked_bytes(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f'Frozen artifact checksum mismatch: {path}')
    return data

def verified(root, name):
    return checked_bytes(root / name, PINS[name])

def json_strict(data):
    def pairs(items):
        result = {}
        for k,v in items:
            require(k not in result, f'Duplicate JSON key: {k}')
            result[k] = v
        return result
    def constant(v):
        raise ValueError(f'Invalid JSON constant: {v}')
    return json.loads(data.decode('utf-8-sig'), object_pairs_hook=pairs, parse_constant=constant)

def numeric_fields(values, fields, label):
    require(isinstance(values,dict), f'{label}: expected JSON object')
    require(set(values)==set(fields), f'{label}: missing {sorted(set(fields)-set(values))}; extra {sorted(set(values)-set(fields))}')
    for k,v in values.items():
        require(type(v) in (int,float) and math.isfinite(v), f'{label}: invalid number for {k}')
    return dict(values)

def validate_input(payload):
    require(isinstance(payload,dict) and set(payload)=={'static_features','dynamic_features'},
            'Expected exactly static_features and dynamic_features objects')
    s = numeric_fields(payload['static_features'], STATIC_FIELDS, 'static')
    d = numeric_fields(payload['dynamic_features'], DYNAMIC_FIELDS, 'dynamic')
    return s,d

def load_verified_code(root, relative):
    # Execute only known, checksum-pinned project code, not import-path or .pyc alternatives.
    src = verified(root, relative)
    module = types.ModuleType('_frozen_' + Path(relative).stem)
    module.__file__ = str(root / relative)
    exec(compile(src, module.__file__, 'exec'), module.__dict__)
    return module

def check_runtime():
    actual = {'python':platform.python_version()}
    for k in RUNTIME:
        if k != 'python':
            actual[k] = importlib.metadata.version(k)
    require(actual==RUNTIME, f'Frozen runtime mismatch: expected {RUNTIME}; found {actual}. Use original .venv; do not auto-upgrade.')
    return actual

def checked_dynamic(root):
    model = json_strict(verified(root,f'{DYNAMIC}/dynamic_research_model.json'))
    module = load_verified_code(root,f'{DYNAMIC}/dynamic_research_inference.py')
    module.validate_model(model)
    require(tuple(model['features'])==DYNAMIC_FIELDS and model['experimental_threshold']==DYNAMIC_THRESHOLD,
            'Unexpected dynamic schema or threshold')
    example = json_strict(verified(root,f'{DYNAMIC}/sample_features.json'))
    expected = json_strict(verified(root,f'{DYNAMIC}/sample_result.json'))
    actual = module.score(model,example)
    require(set(actual)==set(expected) and all(actual[k]==expected[k] for k in actual if k!='research_event_proxy_score')
            and math.isclose(actual['research_event_proxy_score'],expected['research_event_proxy_score'],rel_tol=0,abs_tol=1e-12),
            'Frozen dynamic example replay failed')
    return module,model,example,actual

def static_result(row):
    v = float(row['susceptibility_score'])
    require(math.isfinite(v) and 0<=v<=1,'Invalid static output score')
    require(not bool(row['unseen_category']),'Static category unseen in training; inference withheld')
    require(int(row['screening_class'])==int(v>=STATIC_THRESHOLD),'Static threshold mismatch')
    return {'model_version':'static_v1','susceptibility_score':v,'screening_threshold':STATIC_THRESHOLD,
            'screening_class':int(v>=STATIC_THRESHOLD),'unseen_category':False,
            'scope':'STATIC_SUSCEPTIBILITY_SCREENING_ONLY'}

def dynamic_result(result):
    v=result['research_event_proxy_score']
    require(type(v) in (float,int) and math.isfinite(v) and 0<=v<=1,'Invalid dynamic score')
    require(result['operational_approval'] is False and result['experimental_threshold']==DYNAMIC_THRESHOLD
            and result['experimental_proxy_class']==int(v>=DYNAMIC_THRESHOLD),'Unexpected dynamic output')
    return {'model_version':'dynamic_v1',**result}

def combine(s,d,kind):
    return {'status':'PASS_V1_RESEARCH_INFERENCE','input_kind':kind,'static':s,'dynamic':d,
            'operational_approval':False,'fusion_performed':False,'alert_state':None,
            'location_time_and_input_provenance_verified':False,'model_fits':0,'warning':NOTICE}

class V1Inference:
    def __init__(self,root):
        self.root=Path(root).resolve()
        # All artifacts checked before invoking either model; trusted local joblib only.
        for name in PINS:
            verified(self.root,name)
        self.runtime=check_runtime()
        self.dm,self.dynamic,self.example,_=checked_dynamic(self.root)
        schema=json_strict(verified(self.root,f'{STATIC}/model_schema.json'))
        require(tuple(schema['required_raw_features'])==STATIC_FIELDS and schema['threshold']==STATIC_THRESHOLD,
                'Unexpected static schema or threshold')
        mod=load_verified_code(self.root,f'{STATIC}/predict_static.py')
        self.static=mod.StaticSusceptibility(self.root / STATIC)
        self.pd=mod.pd

    def predict(self,payload,kind='USER_SUPPLIED_PRECOMPUTED_UNVERIFIED'):
        s,d=validate_input(payload)
        # Validate weather using frozen scorer before calling static prediction.
        dy=dynamic_result(self.dm.score(self.dynamic,d))
        result=self.static.predict(self.pd.DataFrame([s],columns=STATIC_FIELDS))
        require(len(result)==1,'Unexpected static output row count')
        st=static_result(result.iloc[0])
        return combine(st,dy,kind)


def self_test():
    def rejects(fn):
        try: fn()
        except (ValueError,OverflowError): return
        raise AssertionError('Expected rejection')
    d=dict(zip(DYNAMIC_FIELDS,[10,25,55,95,180,.33,.02,.35,.01]))
    p={'static_features':DEMO_STATIC,'dynamic_features':d}
    assert validate_input(p)==(DEMO_STATIC,d)
    for bad in [True,'1',float('nan'),float('inf')]:
        rejects(lambda: validate_input({**p,'static_features':{**DEMO_STATIC,'slope':bad}}))
    rejects(lambda: validate_input({**p,'dynamic_features':{**d,'extra':1}}))
    rejects(lambda: validate_input({**p,'dynamic_features':{k:v for k,v in d.items() if k!=DYNAMIC_FIELDS[0]}}))
    rejects(lambda: json_strict(b'{"x":1,"x":2}'))
    rejects(lambda: json_strict(b'{"x":NaN}'))
    row={'susceptibility_score':.35,'screening_class':1,'unseen_category':False}
    assert static_result(row)['screening_class']==1
    rejects(lambda: static_result({**row,'unseen_category':True}))
    rejects(lambda: static_result({**row,'screening_class':0}))
    dy={'research_event_proxy_score':.5,'experimental_threshold':DYNAMIC_THRESHOLD,'experimental_proxy_class':1,'operational_approval':False}
    assert combine(static_result(row),dynamic_result(dy),'SYNTHETIC')['alert_state'] is None
    rejects(lambda: dynamic_result({**dy,'experimental_proxy_class':0}))
    with tempfile.TemporaryDirectory() as td:
        file=Path(td)/'fixture'; file.write_bytes(b'original')
        h=hashlib.sha256(b'original').hexdigest(); assert checked_bytes(file,h)==b'original'
        file.write_bytes(b'changed'); rejects(lambda: checked_bytes(file,h))
    print('Synthetic input validation, checksum tamper rejection, output checks and no-alert contract: PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--self-test',action='store_true')
    group.add_argument('--dynamic-check',action='store_true')
    group.add_argument('--demo',action='store_true')
    group.add_argument('--input',type=Path)
    args=ap.parse_args()
    try:
        if args.self_test:
            self_test(); return 0
        if args.dynamic_check:
            _,_,_,result=checked_dynamic(args.root.resolve())
            print(json.dumps({'status':'PASS_FROZEN_DYNAMIC_SAMPLE_REPLAY','dynamic':dynamic_result(result),'model_fits':0,'alert_state':None},indent=2,allow_nan=False)); return 0
        adapter=V1Inference(args.root)
        if args.demo:
            payload={'static_features':DEMO_STATIC,'dynamic_features':adapter.example}
            result=adapter.predict(payload,'SYNTHETIC_DEMO_NOT_A_REAL_SITE')
        else:
            result=adapter.predict(json_strict(args.input.read_bytes()))
        print(json.dumps(result,indent=2,allow_nan=False)); return 0
    except Exception as exc:
        print(json.dumps({'status':'INFERENCE_UNAVAILABLE','error':str(exc),'static':None,'dynamic':None,
                          'alert_state':None,'operational_approval':False,'warning':NOTICE},indent=2),file=sys.stderr)
        return 1

if __name__=='__main__':
    sys.exit(main())

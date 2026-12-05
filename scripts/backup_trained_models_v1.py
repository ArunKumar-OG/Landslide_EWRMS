"""Read-only V1 model backup. No fitting, predictions, or joblib loading."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

STATIC = 'models/static'
DYNAMIC = 'data/processed/dynamic/dynamic_research_export_v1'
PROTOCOL = 'data/processed/dynamic/dynamic_final_protocol_v1'
EVALUATION = 'data/processed/dynamic/dynamic_final_evaluation_v1'
MANIFEST = 'BACKUP_MANIFEST.json'
PINNED = {
    f'{STATIC}/susceptibility_model.joblib': '4fba15427016cb8ffbdac5ee0fb178e28dc34025aa2308483f3f5a393085eb61',
    f'{STATIC}/model_schema.json': '03ed67af001bcf1d50e63f85989eeb13d6dc5a03be8468ea422a358c6907786d',
    f'{STATIC}/model_metadata.json': '14e40702b745acebac4ac96aeb9d410502363f43650d6e2b9398be5f29afba09',
    f'{STATIC}/predict_static.py': '0862037dac785663d3d6c0e0670acd74e068db3a70c7f4cc75670ce56c29328d',
    f'{STATIC}/requirements-inference.txt': '14f72f4c602cd702b75288cd9e71a0c463a0f9d772477e775aa8864bfa6c5d7f',
    f'{STATIC}/decision_threshold.json': '3832ababa2ddb589c9a0ef8a1dc392bb98e7b629f83c387f84ed301d2723946d',
    f'{STATIC}/heldout_evaluation_record.json': 'f2f78b79dae022752139ea3254eebd47ce4375477ceb6ddf8dd95cfee42408a4',
    f'{DYNAMIC}/research_export_complete.json': 'f4e260702c6fee8591fe5c9c7a8eea2a0bff9b85c67470e607984b14aa953142',
    f'{DYNAMIC}/dynamic_research_model.json': '574bb3e9d67e6cab758305ff20f32c7c483a6dd892abdc05838a06ac7fccc7f2',
    f'{DYNAMIC}/dynamic_research_inference.py': 'b0b518b77ba64c8c22f58a99c9264d1d2a559cc34446d83250c2a1d23474779f',
    f'{PROTOCOL}/final_protocol_complete.json': 'c733dca0eeccb3219e94d0f956604d2d0b02f15fcaa85e59d467bcdf553b7b43',
    f'{EVALUATION}/final_evaluation_complete.json': 'cfcb01fae26c5dcf062c67a9a16e712481ef5d03d717846b9818f5d1b7afa6f3',
}
REQUIRED_STATIC = ['complete.json','evaluation_metrics.json','test_metrics.csv',
                   'state_test_metrics.csv','feature_importance.csv']
REQUIRED_RUNTIME = {'python':'3.14.4','scikit-learn':'1.9.1','numpy':'2.4.6','pandas':'3.1.0','joblib':'1.6.0'}

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def stream_hash(f):
    h = hashlib.sha256()
    for block in iter(lambda: f.read(1024*1024), b''):
        h.update(block)
    return h.hexdigest()

def digest(p):
    with p.open('rb') as f:
        return stream_hash(f)

def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def safe_name(s):
    p = PurePosixPath(s)
    return bool(s) and not p.is_absolute() and '..' not in p.parts and '\\' not in s and ':' not in s and p.as_posix()==s

def expected_hashes(root):
    checks = dict(PINNED)
    for n,h in checks.items():
        require((root/n).is_file(), f'Missing required artifact: {n}')
        require(digest(root/n)==h, f'Frozen artifact checksum mismatch: {n}')
    for folder,name,status in [(DYNAMIC,'research_export_complete.json','PASS_DYNAMIC_RESEARCH_MODEL_EXPORT'),
                               (PROTOCOL,'final_protocol_complete.json','PASS_FROZEN_FINAL_RESEARCH_PROTOCOL'),
                               (EVALUATION,'final_evaluation_complete.json','PASS_FINAL_2025_PROXY_EVALUATION')]:
        m = read_json(root/folder/name)
        require(m['status']==status, f'Unexpected manifest status: {name}')
        require(bool(m['output_sha256']), f'Empty output hashes: {name}')
        for f,h in m['output_sha256'].items():
            require(safe_name(f), f'Unsafe manifest path: {f}')
            n=f'{folder}/{f}'
            require(n not in checks or checks[n]==h, f'Inconsistent pinned hash: {n}')
            require((root/n).is_file() and digest(root/n)==h, f'Missing or modified artifact: {n}')
            checks[n]=h
    for f in REQUIRED_STATIC:
        require((root/STATIC/f).is_file(), f'Missing static evaluation artifact: {f}')
    return checks

def runtime():
    v={'python':platform.python_version()}
    for k in REQUIRED_RUNTIME:
        if k=='python': continue
        try: v[k]=importlib.metadata.version(k)
        except importlib.metadata.PackageNotFoundError: v[k]=None
    return v

def files_for_backup(root):
    files={}
    for folder in [STATIC,DYNAMIC,PROTOCOL,EVALUATION]:
        d=root/folder
        require(d.is_dir() and not d.is_symlink(), f'Missing or linked directory: {d}')
        for p in sorted(d.rglob('*')):
            if '__pycache__' in p.parts or p.suffix in ('.pyc','.pyo'): continue
            require(not p.is_symlink(), f'Symlink not allowed: {p}')
            if p.is_file():
                n=p.relative_to(root).as_posix()
                require(safe_name(n), f'Unsafe archive path: {n}')
                files[n]=p
    return files

def verify_archive(path, pins=PINNED):
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        require(len(names)==len(set(names)) and all(safe_name(n) for n in names), 'Duplicate/unsafe archive members')
        m=json.loads(z.read(MANIFEST))
        require(m['scope']=='FROZEN_V1_RESEARCH_MODEL_BACKUP_NOT_OPERATIONAL', 'Unexpected backup scope')
        records=m['files']
        require(set(names)==set(records)|{MANIFEST}, 'Archive membership mismatch')
        for n,h in pins.items():
            require(n in records and records[n]['sha256']==h, f'Pinned archive artifact mismatch: {n}')
        # Also check the original export/evaluation manifests inside the archive.
        if pins == PINNED:
            for folder,name in [(DYNAMIC,'research_export_complete.json'),(PROTOCOL,'final_protocol_complete.json'),(EVALUATION,'final_evaluation_complete.json')]:
                a=json.loads(z.read(f'{folder}/{name}'))
                for f,h in a['output_sha256'].items():
                    require(safe_name(f) and records.get(f'{folder}/{f}',{}).get('sha256')==h, f'Original manifest mismatch: {f}')
        for n,entry in records.items():
            require(z.getinfo(n).file_size==entry['bytes'], f'Archive size mismatch: {n}')
            with z.open(n) as f:
                require(stream_hash(f)==entry['sha256'], f'Archive member hash mismatch: {n}')
        return m

def create_archive(files, path, pins, metadata):
    entries={n:{'bytes':p.stat().st_size,'sha256':digest(p)} for n,p in files.items()}
    for n,h in pins.items():
        require(n in entries and entries[n]['sha256']==h, f'Input changed or missing: {n}')
    m={'scope':'FROZEN_V1_RESEARCH_MODEL_BACKUP_NOT_OPERATIONAL',
       'created_utc':datetime.now(timezone.utc).isoformat(), 'files':entries,
       'model_fits':0,'new_predictions':0,'source_files_modified':False, **metadata}
    # Reserve the destination exclusively: never overwrite a previous backup.
    require(not path.exists(), f'Backup already exists: {path}')
    fd,tmp=tempfile.mkstemp(prefix='.backup_',suffix='.zip',dir=path.parent)
    os.close(fd); tmp=Path(tmp)
    try:
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for n,p in files.items(): z.write(p,n)
            z.writestr(MANIFEST,json.dumps(m,indent=2,sort_keys=True)+'\n')
        verify_archive(tmp,pins)
        # Exclusive creation plus verified copy; no overwrite on any OS.
        created=False
        try:
            with path.open('xb') as dst:
                created=True
                with tmp.open('rb') as src:
                    import shutil
                    shutil.copyfileobj(src,dst)
            verify_archive(path,pins)
        except Exception:
            if created: path.unlink(missing_ok=True)
            raise
    finally:
        tmp.unlink(missing_ok=True)
    return m

def self_test():
    with tempfile.TemporaryDirectory() as td:
        d=Path(td); source=d/'sample'; source.write_bytes(b'original model fixture')
        pin={'test/model.bin':digest(source)}; out=d/'backup.zip'
        create_archive({'test/model.bin':source},out,pin,{})
        verify_archive(out,pin)
        try: create_archive({'test/model.bin':source},out,pin,{})
        except ValueError: pass
        else: raise AssertionError('Overwrite not rejected')
        bad=d/'bad.zip'
        with zipfile.ZipFile(out) as z, zipfile.ZipFile(bad,'w') as b:
            for n in z.namelist(): b.writestr(n,b'corrupt' if n=='test/model.bin' else z.read(n))
        try: verify_archive(bad,pin)
        except ValueError: pass
        else: raise AssertionError('Tampered member accepted')
        require(source.read_bytes()==b'original model fixture','Source changed')
    print('Synthetic archive creation, checksum replay, overwrite prevention and tamper rejection: PASS')

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    a.add_argument('--destination',type=Path,help='Backup directory, preferably a separate physical drive')
    a.add_argument('--verify',type=Path,help='Verify existing ZIP without extracting or loading models')
    a.add_argument('--self-test',action='store_true')
    args=a.parse_args()
    if args.self_test: self_test(); return
    if args.verify:
        m=verify_archive(args.verify)
        print(json.dumps({'status':'PASS_V1_BACKUP_VERIFICATION','files_verified':len(m['files']), 'archive_sha256':digest(args.verify),'archive':str(args.verify.resolve())},indent=2)); return
    root=args.root.resolve(); pins=expected_hashes(root)
    print(f'Frozen model and evaluation artifact hashes: {len(pins)}/{len(pins)} PASS')
    files=files_for_backup(root)
    v=runtime(); matches=v==REQUIRED_RUNTIME
    if not matches: print('WARNING: Current runtime differs from original static runtime. Backup can proceed; do not load the static model until restored runtime matches.')
    dest=(args.destination or root/'backups').resolve()
    for folder in (STATIC,DYNAMIC,PROTOCOL,EVALUATION):
        require(not dest.is_relative_to((root/folder).resolve()),'Backup destination must be outside source directories')
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/('landslide_models_v1_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.zip')
    m=create_archive(files,path,pins,{'runtime_observed':v,'static_runtime_required':REQUIRED_RUNTIME,'runtime_matches':matches,
        'includes_raw_datasets':False,'operational_approval':False})
    print(json.dumps({'status':'PASS_V1_MODEL_BACKUP','archive':str(path),'archive_bytes':path.stat().st_size,
        'archive_sha256':digest(path),'files_verified':len(m['files']),'frozen_hashes_verified':len(pins),
        'runtime_matches':matches,'model_fits':0,'new_predictions':0,'source_files_modified':False},indent=2))

if __name__=='__main__': main()

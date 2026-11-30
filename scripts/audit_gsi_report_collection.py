"""Read-only PDF collection triage; no event labels or OCR. Python 3.10+."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, csv, hashlib, json, re, tempfile, shutil
import pymupdf as pdf

ROOT = Path(r'E:\Landslide_ML')
RAW = Path('data/raw/landslides/GSI_evidence_reports')
OUT = Path('data/processed/dynamic/gsi_report_collection_audit_v1')
# Signals only: dates can be survey/report dates; coordinates may refer to maps.
PATTERNS = {
    'date_signal': re.compile(r'\b(?:\d{1,2}[./-]\d{1,2}[./-](?:19|20)\d{2}|(?:19|20)\d{2}[./-]\d{1,2}[./-]\d{1,2}|\d{1,2}(?:st|nd|rd|th)?\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*,?\s*(?:19|20)\d{2})\b', re.I),
    'coordinate_signal': re.compile(r'\b(?:latitude|longitude|lat\.|long\.|gps|coordinates?)\b|\b\d{1,3}\s*[°º⁰]\s*\d{1,2}', re.I),
    'slide_id_signal': re.compile(r'\b(?:slide\s*(?:no\.?|number|id)|landslide\s*(?:id|no\.?|number))\b|\b[A-Z]{2,4}/[A-Z]{2,8}/\w{3,8}/(?:19|20)\d{2}/\d+\b', re.I),
    'trigger_signal': re.compile(r'\b(?:rainfall|heavy rain|cloud\s*burst|cyclone|precipitation|triggering factor)\b', re.I),
    'history_signal': re.compile(r'\b(?:history|initiation|reactivat\w*|occurrence|occurred|date of (?:failure|event))\b', re.I),
    'annexure_signal': re.compile(r'\b(?:annexure|annex|appendix|inventory|geoparametric|geo-parametric)\b', re.I),
    'gis_signal': re.compile(r'\b(?:shapefile|geodatabase|GIS file|FLIM|\.xlsx|\.shp|\.gpkg)\b', re.I),
}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def write_csv(path, rows, fields):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    with path.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f); assert r.fieldnames==fields and sum(1 for _ in r)==len(rows)

def inspect(path, digest, textdir):
    row=dict(page_count=0, pages_with_text=0, low_text_pages=0, candidate_pages=0,
             strong_signal_pages=0, embedded_file_count=0, embedded_filenames='',
             metadata_title='', repaired=False, status='READ_ERROR', error='')
    pages=[]
    target=textdir/(digest+'.txt')
    tmp=target.with_suffix('.tmp')
    try:
        with pdf.open(path) as doc:
            if not doc.is_pdf: raise ValueError('Not a PDF document')
            row['page_count']=len(doc)
            row['repaired']=bool(doc.is_repaired)
            if doc.needs_pass: raise ValueError('Password required')
            if not len(doc): raise ValueError('Empty PDF')
            row['metadata_title']=(doc.metadata or {}).get('title') or ''
            names=doc.embfile_names()
            row['embedded_file_count']=len(names)
            row['embedded_filenames']=' | '.join(names)
            with tmp.open('w',encoding='utf-8') as f:
                for i,page in enumerate(doc,1):
                    text=page.get_text('text',sort=True)
                    chars=len(re.sub(r'\s+','',text))
                    flags={k:int(bool(p.search(text))) for k,p in PATTERNS.items()}
                    # These flags are prioritization signals, never extracted event evidence.
                    strong=bool(flags['date_signal'] and (flags['coordinate_signal'] or flags['slide_id_signal']))
                    candidate=bool(strong or (flags['annexure_signal'] and (flags['coordinate_signal'] or flags['slide_id_signal'])) or (flags['history_signal'] and flags['date_signal'] and flags['trigger_signal']) or flags['gis_signal'])
                    pages.append(dict(sha256=digest,page_number=i,text_chars=chars,low_text=int(chars<80),candidate=int(candidate),strong_signal=int(strong),**flags))
                    f.write(f'\n===== PDF PAGE {i} =====\n{text}\n')
            row['pages_with_text']=sum(not p['low_text'] for p in pages)
            row['low_text_pages']=sum(p['low_text'] for p in pages)
            row['candidate_pages']=sum(p['candidate'] for p in pages)
            row['strong_signal_pages']=sum(p['strong_signal'] for p in pages)
            row['status']='TEXT_REVIEW' if row['pages_with_text'] else 'LOW_TEXT_REVIEW'
        tmp.replace(target)
    except Exception as e:
        row['error']=f'{type(e).__name__}: {e}'[:500]
        row['status']='READ_ERROR'
        tmp.unlink(missing_ok=True)
        pages=[]
    return row,pages

def run(root):
    base=root/RAW; out=root/OUT
    if not base.is_dir(): raise FileNotFoundError(base)
    paths=sorted((p for p in base.rglob('*') if p.is_file() and p.suffix.lower()=='.pdf'),key=lambda p:p.relative_to(base).as_posix().casefold())
    if not paths: raise ValueError('No PDF files found')
    if out.exists(): raise FileExistsError(f'Output already exists: {out}. Preserve it and rename it before rerunning.')
    out.mkdir(parents=True); textdir=out/'page_text'; textdir.mkdir()
    grouped=defaultdict(list)
    for p in paths:
        grouped[sha(p)].append(p)
    rows=[]; page_rows=[]; queue=[]; duplicates=[]
    def reference(p): return p.relative_to(base).parts[0].casefold()=='reference'
    for i,(digest,members) in enumerate(grouped.items(),1):
        canonical=sorted(members,key=lambda p:(reference(p),p.relative_to(base).as_posix().casefold()))[0]
        rel=canonical.relative_to(base).as_posix()
        meta,pages=inspect(canonical,digest,textdir)
        for p in pages: p['canonical_path']=rel
        page_rows.extend(pages)
        priority=('REFERENCE_ONLY' if all(reference(p) for p in members) else
                  'READ_ERROR_REVIEW' if meta['status']=='READ_ERROR' else
                  'LOW_TEXT_REVIEW' if not meta['pages_with_text'] else
                  'P1_DATED_LOCATION_SIGNALS' if meta['strong_signal_pages'] else
                  'P2_OTHER_EVIDENCE_SIGNALS' if meta['candidate_pages'] or meta['embedded_file_count'] else 'P3_GENERAL_REVIEW')
        groups=' | '.join(sorted({p.relative_to(base).parts[0] if len(p.relative_to(base).parts)>1 else 'ROOT' for p in members}))
        queue.append(dict(sha256=digest,canonical_path=rel,folder_groups=groups,copy_count=len(members),priority=priority,**meta))
        for p in members:
            r=p.relative_to(base).as_posix()
            rows.append(dict(relative_path=r,filename=p.name,folder=p.relative_to(base).parts[0] if len(p.relative_to(base).parts)>1 else 'ROOT',bytes=p.stat().st_size,sha256=digest,canonical_path=rel,exact_duplicate=int(p!=canonical),reference=int(reference(p))))
            if len(members)>1: duplicates.append(dict(sha256=digest,relative_path=r,canonical_path=rel,copy_count=len(members),exact_duplicate=int(p!=canonical)))
        print(f'[{i}/{len(grouped)}] {rel} | {meta["page_count"]} pages | {priority} | copies {len(members)}',flush=True)
    rank={'P1_DATED_LOCATION_SIGNALS':0,'P2_OTHER_EVIDENCE_SIGNALS':1,'P3_GENERAL_REVIEW':2,'LOW_TEXT_REVIEW':3,'READ_ERROR_REVIEW':4,'REFERENCE_ONLY':5}
    queue.sort(key=lambda r:(rank[r['priority']],-r['strong_signal_pages'],-r['candidate_pages'],r['canonical_path']))
    names=Counter(r['filename'].casefold() for r in rows)
    repeated=[dict(r,filename_group_count=names[r['filename'].casefold()]) for r in rows if names[r['filename'].casefold()]>1]
    folder_rows=[dict(folder=k,files=v) for k,v in sorted(Counter(r['folder'] for r in rows).items())]
    files={
        'report_inventory.csv':(rows,list(rows[0])),
        'report_review_queue.csv':(queue,list(queue[0])),
        'page_evidence_signals.csv':(page_rows,['sha256','page_number','text_chars','low_text','candidate','strong_signal',*PATTERNS,'canonical_path']),
        'exact_duplicate_groups.csv':(duplicates,['sha256','relative_path','canonical_path','copy_count','exact_duplicate']),
        'repeated_filenames.csv':(repeated,[*rows[0],'filename_group_count']),
        'folder_report_counts.csv':(folder_rows,['folder','files']),
    }
    for name,(rs,fields) in files.items(): write_csv(out/name,rs,fields)
    errors=sum(r['status']=='READ_ERROR' for r in queue)
    result=dict(status='PASS_COLLECTION_AUDIT' if not errors else 'REVIEW_READ_ERRORS',scope='PDF_TEXT_TRIAGE_ONLY',pdf_files=len(paths),unique_sha256=len(grouped),exact_duplicate_copies=len(paths)-len(grouped),duplicate_groups=sum(len(v)>1 for v in grouped.values()),repeated_filename_groups=sum(v>1 for v in names.values()),bytes_total=sum(r['bytes'] for r in rows),pages_read=len(page_rows),low_text_pages=sum(p['low_text'] for p in page_rows),candidate_pages=sum(p['candidate'] for p in page_rows),strong_signal_pages=sum(p['strong_signal'] for p in page_rows),read_errors=errors,priority_counts=dict(Counter(r['priority'] for r in queue)),ocr_performed=False,approved_training_labels=0,events_merged=0,output_sha256={name:sha(out/name) for name in files})
    (out/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2)); print('Output:',out)
    return result

def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); base=root/RAW; (base/'Mizoram').mkdir(parents=True); (base/'Nagaland').mkdir(); (base/'Reference').mkdir()
        a=base/'Mizoram'/'test.pdf'
        with pdf.open() as d:
            p=d.new_page(); p.insert_text((50,50),'Annexure I: Slide No. MZ/AZL/84A10/2024/069\nLatitude 23.7 Longitude 92.7\nHistory 28.05.2024 Triggering factor Rainfall')
            d.new_page(); d.embfile_add('inventory.csv',b'id,date\n1,2024-05-28\n'); d.save(a)
        shutil.copyfile(a,base/'Nagaland'/'test.pdf')
        with pdf.open() as d: d.new_page(); d.save(base/'Reference'/'test.pdf')
        (base/'broken.pdf').write_bytes(b'not a pdf')
        r=run(root)
        assert r['pdf_files']==4 and r['unique_sha256']==3 and r['exact_duplicate_copies']==1
        assert r['repeated_filename_groups']==1 and r['pages_read']==3 and r['low_text_pages']==2
        assert r['strong_signal_pages']==1 and r['read_errors']==1 and r['approved_training_labels']==0
        assert r['priority_counts']['P1_DATED_LOCATION_SIGNALS']==1
        assert r['status']=='REVIEW_READ_ERRORS'
        try: run(root)
        except FileExistsError: pass
        else: raise AssertionError('Overwrite guard failed')
        assert sha(a)==sha(base/'Nagaland'/'test.pdf')
    print('Synthetic PDF text, exact duplicate, repeated filename, blank page, embedded file, corrupt PDF, CSV readback and overwrite guard: PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test()
    else: run(a.root)

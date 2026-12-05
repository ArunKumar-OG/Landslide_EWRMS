"""Read-only GSI evidence inventory and searchable-page triage for research V2.
No automated event approval, OCR, date correction, model fit or test scoring.
Run from the project root. Extracted text is only a navigation aid: inspect the
original PDF page, tables/maps and report context before accepting any evidence.
"""
import argparse
import csv
import hashlib
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

LINK_SHA = 'ff049f08b07727dcd3738907122162c970a5195501e95dabb78e91b472f09bfa'
SCREEN_SHA = '18c406dcd53e911d3f43e4a7b14ced0b0a75b76065609607a56ae4a77bf2dafe'
MONTHS = r'(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)'
DATE = re.compile(r'\b(?:20\d{2}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]20\d{2}|\d{1,2}(?:st|nd|rd|th)?\s+'+MONTHS+r'\.?\s*,?\s*20\d{2}|'+MONTHS+r'\.?\s+\d{1,2}(?:st|nd|rd|th)?\s*,?\s*20\d{2})\b', re.I)
COORD = re.compile(r'\b(?:latitude|longitude|lat\.|long\.|lon\.|coordinates?|GPS)\b|\b\d{1,3}\s*[°º]|\b(?:2[0-9]|3[0-9])\.\d{3,}\s*[,;/ ]\s*(?:[7-9][0-9])\.\d{3,}', re.I)
RAIN = re.compile(r'\b(?:rain(?:fall|storm|s|y)?|precipitation|cloud\s*burst|cyclon\w*|monsoon|saturat\w*)\b', re.I)
SLIDE = re.compile(r'\b(?:landslide\w*|slope\s+failure\w*|debris\s+(?:flow|slide)\w*|rock\s*(?:slide|fall)\w*|reactivat\w*)\b', re.I)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, cols):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def key(s):
    return str(s).replace('\\','/').strip('/').casefold()


def backend():
    try:
        import pymupdf as fitz
        return 'PyMuPDF', fitz
    except ImportError:
        try:
            import fitz
            if hasattr(fitz, 'open'):
                return 'PyMuPDF', fitz
        except ImportError:
            pass
    try:
        import pypdf
        return 'pypdf', pypdf
    except ImportError:
        raise RuntimeError('No supported PDF text reader found. Send this error; do not modify the training environment yet.')


def pages(path, engine):
    name, lib = engine
    if name == 'PyMuPDF':
        with lib.open(str(path)) as doc:
            require(not doc.needs_pass, 'Encrypted PDF requires password')
            for i, page in enumerate(doc, 1):
                try:
                    text, error = page.get_text('text'), ''
                except Exception as exc:
                    text, error = '', f'{type(exc).__name__}: {exc}'
                yield i, text, error
    else:
        with path.open('rb') as f:
            doc = lib.PdfReader(f, strict=False)
            require(not doc.is_encrypted, 'Encrypted PDF requires password')
            for i, page in enumerate(doc.pages, 1):
                try:
                    text, error = page.extract_text() or '', ''
                except Exception as exc:
                    text, error = '', f'{type(exc).__name__}: {exc}'
                yield i, text, error


def hints(text):
    flat = re.sub(r'\s+', ' ', text)
    dates = list(dict.fromkeys(m.group() for m in DATE.finditer(flat)))
    years = sorted({int(y) for d in dates for y in re.findall(r'\b20\d{2}\b', d)})
    historical = any(2007 <= y <= 2023 for y in years)
    later = any(y >= 2024 for y in years)
    loc, rain, slide = (bool(p.search(flat)) for p in (COORD, RAIN, SLIDE))
    if historical and loc and rain and slide:
        priority = 'P1_HISTORICAL_DATE_LOCATION_RAIN_FAILURE_HINTS'
    elif historical and slide and (loc or rain):
        priority = 'P2_HISTORICAL_DATE_PARTIAL_HINTS'
    elif historical and slide:
        priority = 'P3_HISTORICAL_DATE_FAILURE_HINTS'
    elif later and slide:
        priority = 'P4_2024_OR_LATER_REVIEW_ONLY'
    elif slide and loc and rain:
        priority = 'P5_DATE_MISSING_OR_OTHER_DATE_REVIEW'
    else:
        priority = 'INDEX_ONLY'
    excerpts = []
    for pattern in (DATE, COORD, RAIN, SLIDE):
        m = pattern.search(flat)
        if m:
            excerpts.append(flat[max(0,m.start()-100):m.end()+130])
    return dict(priority=priority, date_strings=' | '.join(dates),
                years_mentioned_in_date_strings=';'.join(map(str,years)),
                historical_date_hint=historical, later_date_hint=later,
                location_hint=loc, rainfall_hint=rain, landslide_hint=slide,
                excerpts=' || '.join(dict.fromkeys(excerpts)))


def build(raw, packets, links, out, engine):
    pdfs = sorted(p for p in raw.rglob('*') if p.is_file() and p.suffix.lower()=='.pdf')
    require(pdfs, 'No report PDFs found')
    report_links = [r for r in links if r['origin']=='REPORT_QUEUE']
    by_path = defaultdict(list)
    for r in report_links:
        by_path[key(r['source_reference'])].append(r)
    packet_paths = sorted(packets.glob('*.txt')) if packets.is_dir() else []
    packet_by_stem = defaultdict(list)
    for p in packet_paths:
        m = re.fullmatch(r'\d+_(.+)_([0-9a-fA-F]{8})\.txt', p.name)
        if m:
            packet_by_stem[m[1].casefold()].append((p,m[2].lower()))
    entries = []
    groups = defaultdict(list)
    for p in pdfs:
        rel = p.relative_to(raw).as_posix()
        digest = sha(p)
        packet_candidates = packet_by_stem.get(p.stem.casefold(), [])
        prefix = [q.name for q,h in packet_candidates if digest.startswith(h)]
        reference = rel.split('/')[0].casefold()=='reference' and '/' in rel
        rl = by_path.get(key(rel), [])
        row = dict(report_path=rel, folder=rel.split('/')[0] if '/' in rel else 'ROOT',
                   bytes=p.stat().st_size, pdf_sha256=digest, reference_folder=reference,
                   prior_packet_filename_hints=';'.join(q.name for q,h in packet_candidates),
                   prior_packet_hash_prefix_hints=';'.join(prefix),
                   v1_report_links=len(rl), v1_weather_units=len({r['weather_unit_id'] for r in rl}),
                   canonical_report='', exact_duplicate=False, page_count=0, text_pages=0,
                   low_text_pages=0, page_errors=0, historical_hint_pages=0,
                   priority_review_pages=0, scan_status='', scan_error='')
        entries.append(row)
        groups[digest].append(row)
    for group in groups.values():
        canonical = sorted(group,key=lambda r:(r['reference_folder'], -r['v1_report_links'], r['report_path']))[0]
        for r in group:
            r['canonical_report'] = canonical['report_path']
            r['exact_duplicate'] = r is not canonical
    lookup = {key(r['report_path']):r for r in entries}
    link_audit=[]
    for r in report_links:
        m=lookup.get(key(r['source_reference']))
        link_audit.append({**r,'report_found':m is not None,
                           'pdf_sha256':m['pdf_sha256'] if m else '',
                           'canonical_report':m['canonical_report'] if m else '',
                           'evidence_status':'REVIEW_REQUIRED_NOT_VERIFIED'})
    textdir=out/'page_text'; textdir.mkdir(parents=True)
    page_cols=['report_path','pdf_sha256','pdf_page','text_file','text_characters','page_status','page_error',
               'priority','date_strings','years_mentioned_in_date_strings','historical_date_hint','later_date_hint',
               'location_hint','rainfall_hint','landslide_hint','excerpts','approved_for_training']
    page_rows=[]; queue=[]
    for row in entries:
        if row['exact_duplicate']:
            row['scan_status']='EXACT_DUPLICATE_ALIAS_NOT_RESCANNED'; continue
        if row['reference_folder']:
            row['scan_status']='REFERENCE_FOLDER_DEFERRED'; continue
        file=textdir/(row['pdf_sha256']+'.jsonl')
        try:
            with file.open('w',encoding='utf-8') as f:
                for i,text,error in pages(raw/row['report_path'],engine):
                    row['page_count']+=1
                    n=len(text.strip())
                    status='PAGE_ERROR' if error else 'LOW_TEXT_MANUAL_VISUAL_REVIEW' if n<80 else 'TEXT_EXTRACTED'
                    row['page_errors']+=bool(error)
                    row['low_text_pages']+=not error and n<80
                    row['text_pages']+=not error and n>=80
                    h=hints(text)
                    p=dict(report_path=row['report_path'],pdf_sha256=row['pdf_sha256'],pdf_page=i,
                           text_file=file.relative_to(out).as_posix(),text_characters=n,page_status=status,
                           page_error=error,**h,approved_for_training=False)
                    row['historical_hint_pages']+=h['historical_date_hint']
                    if h['priority']!='INDEX_ONLY' or status!='TEXT_EXTRACTED':
                        queue.append(p); row['priority_review_pages']+=1
                    page_rows.append(p)
                    f.write(json.dumps({'pdf_page':i,'text':text,'error':error},ensure_ascii=False)+'\n')
            row['scan_status']='PARTIAL_PAGE_ERRORS' if row['page_errors'] else 'INDEXED'
            require(row['page_count']>0,'PDF yielded no pages')
        except Exception as exc:
            row['scan_status']='PDF_READ_ERROR'
            row['scan_error']=f'{type(exc).__name__}: {exc}'
        print(f"{row['report_path']}: {row['page_count']} pages; {row['priority_review_pages']} review pages; {row['scan_status']}",flush=True)
    # Historical hints first, then manual visual review, then later/other pages.
    queue.sort(key=lambda r:(r['priority']=='INDEX_ONLY',r['priority'],r['report_path'],r['pdf_page']))
    write_csv(out/'report_inventory.csv',entries,list(entries[0]))
    write_csv(out/'report_page_index.csv',page_rows,page_cols)
    write_csv(out/'report_evidence_review_queue.csv',queue,page_cols)
    write_csv(out/'v1_report_link_audit.csv',link_audit,list(link_audit[0]) if link_audit else ['report_found','evidence_status'])
    errors=sum(r['scan_status'] in ('PDF_READ_ERROR','PARTIAL_PAGE_ERRORS') for r in entries)
    return dict(status='PASS_REPORT_EVIDENCE_TRIAGE' if not errors and all(r['report_found'] for r in link_audit) else 'REVIEW_REPORT_READ_OR_LINK_ERRORS',
                scope='PAGE_HINTS_ONLY_NO_EVENT_OR_TRAINING_APPROVAL',pdf_files=len(entries),
                unique_pdf_hashes=len(groups),exact_duplicate_aliases=sum(r['exact_duplicate'] for r in entries),
                nonreference_pdf_files=sum(not r['reference_folder'] for r in entries),
                packet_text_files=len(packet_paths),pdfs_with_packet_filename_hints=sum(bool(r['prior_packet_filename_hints']) for r in entries),
                pdfs_with_packet_hash_prefix_hints=sum(bool(r['prior_packet_hash_prefix_hints']) for r in entries),
                v1_report_links=len(link_audit),v1_report_links_found=sum(r['report_found'] for r in link_audit),
                v1_report_weather_units=len({r['weather_unit_id'] for r in report_links}),
                pdf_read_or_page_error_documents=errors,pages_indexed=len(page_rows),
                low_text_pages=sum(r['low_text_pages'] for r in entries),
                page_errors=sum(r['page_errors'] for r in entries),review_queue_pages=len(queue),
                review_priority_counts=dict(Counter(r['priority'] for r in queue)),
                historical_date_hint_pages=sum(r['historical_date_hint'] for r in page_rows),
                event_dates_verified=0,coordinates_verified=0,triggers_verified=0,approved_for_training=0,
                previous_4149_candidates_admitted=0,labels_changed=False,splits_changed=False,
                model_fits=0,new_test_predictions=0,ocr_performed=False,
                pdf_reader=engine[0],output_sha256={p.name:sha(p) for p in sorted(out.glob('*.csv'))},
                page_text_sha256={p.relative_to(out).as_posix():sha(p) for p in sorted(textdir.glob('*.jsonl'))})


def synthetic_pdf(path, text):
    # Minimal valid one-page PDF for a dependency-free extraction fixture.
    stream=f'BT /F1 12 Tf 30 700 Td ({text}) Tj ET'.encode('ascii')
    objs=[b'<< /Type /Catalog /Pages 2 0 R >>',b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
          b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>',
          b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
          b'<< /Length '+str(len(stream)).encode()+b' >>\nstream\n'+stream+b'\nendstream']
    buf=bytearray(b'%PDF-1.4\n'); offsets=[0]
    for i,obj in enumerate(objs,1):
        offsets.append(len(buf)); buf.extend(f'{i} 0 obj\n'.encode()+obj+b'\nendobj\n')
    xref=len(buf); buf.extend(b'xref\n0 6\n0000000000 65535 f \n')
    for offset in offsets[1:]: buf.extend(f'{offset:010d} 00000 n \n'.encode())
    buf.extend(f'trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode())
    path.write_bytes(buf)


def self_test():
    require(hints('Landslide on 12 July 2016. Latitude 27.12 longitude 92.34. Heavy rainfall.')['priority'].startswith('P1'), 'Historical hint failed')
    require(hints('Landslide on 12 July 2025. Latitude 27.12 longitude 92.34. Heavy rainfall.')['priority'].startswith('P4'), 'Later date isolation failed')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); raw=root/'raw'; packets=root/'packets'; out=root/'out'
        raw.mkdir(); packets.mkdir(); out.mkdir()
        p=raw/'event.pdf'; synthetic_pdf(p,'Landslide on 12 July 2016. Latitude 27.12 longitude 92.34. Heavy rainfall triggered a slope failure.')
        (raw/'alias.pdf').write_bytes(p.read_bytes())
        (packets/f'01_event_{sha(p)[:8]}.txt').write_text('old packet',encoding='utf-8')
        result=build(raw,packets,[dict(origin='REPORT_QUEUE',source_reference='event.pdf',weather_unit_id='u1')],out,backend())
        require(result['status']=='PASS_REPORT_EVIDENCE_TRIAGE' and result['pdf_files']==2 and result['exact_duplicate_aliases']==1 and result['v1_report_links_found']==1 and result['pages_indexed']==1 and result['historical_date_hint_pages']==1 and result['approved_for_training']==0,'Synthetic audit failed')
    print('Synthetic PDF extraction, hash deduplication, historical date hints and no-approval guards: PASS')


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--root',type=Path,default=Path.cwd()); a.add_argument('--self-test',action='store_true')
    args=a.parse_args()
    if args.self_test: self_test(); return
    root=args.root.resolve(); processed=root/'data/processed'; dynamic=processed/'dynamic'; land=processed/'landslides'
    links=dynamic/'dynamic_research_dataset_v1/candidate_source_links.csv'
    screen=land/'inventory_expansion_screening_v1/screening_complete.json'
    require(sha(links)==LINK_SHA,'V1 source-link checksum mismatch')
    require(sha(screen)==SCREEN_SHA,'V2 screening manifest checksum mismatch')
    manifest=json.loads(screen.read_text(encoding='utf-8-sig'))
    require(manifest['approved_for_training']==0 and manifest['review_records']==4149,'Review-only policy mismatch')
    records=read_csv(links)
    require(len(records)==1547 and sum(r['origin']=='REPORT_QUEUE' for r in records)==340,'Unexpected V1 link counts')
    require(all(r['approved_training_label'].casefold()=='false' for r in records),'Unexpected training approval')
    raw=root/'data/raw/landslides/GSI_evidence_reports'; packets=dynamic/'gsi_text_packets_v1'
    out=land/'gsi_report_evidence_triage_v1'
    require(not out.exists(),'Output already exists; preserve it and send existing audit results')
    engine=backend()
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.gsi_triage_',dir=out.parent) as tmp:
        work=Path(tmp)/'result'; work.mkdir()
        result=build(raw,packets,records,work,engine)
        result['input_sha256']={'v1_source_links':sha(links),'v2_screening_manifest':sha(screen)}
        for name in ('packet_manifest.csv','complete.json'):
            p=packets/name
            if p.is_file(): result['input_sha256']['prior_packet_'+name]=sha(p)
        (work/'report_audit_complete.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        require(not out.exists(),'Output appeared during run; refusing overwrite')
        work.rename(out)
    print(json.dumps({k:v for k,v in result.items() if k!='page_text_sha256'},indent=2))
    print('Output:',out)

if __name__=='__main__':
    main()

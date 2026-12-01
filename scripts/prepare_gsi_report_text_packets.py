"""Create page-referenced text packets from audited PDFs; no OCR or labels."""
import argparse, csv, json, tempfile
from pathlib import Path
import pymupdf
from audit_gsi_report_collection import ROOT, RAW, OUT as AUDIT, sha, run as audit
OUT=Path('data/processed/dynamic/gsi_text_packets_v1')
def require(ok,msg):
    if not ok: raise ValueError(msg)
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def run(root,limit):
    base=root/AUDIT; out=root/OUT
    marker=json.loads((base/'complete.json').read_text(encoding='utf-8'))
    require(marker['status']=='PASS_COLLECTION_AUDIT','Audit not complete')
    for name in ('report_inventory.csv','report_review_queue.csv','page_evidence_signals.csv'):
        require(sha(base/name)==marker['output_sha256'][name],f'Checksum mismatch: {name}')
    queue=read(base/'report_review_queue.csv'); pages=read(base/'page_evidence_signals.csv')
    require(len(queue)==marker['unique_sha256'] and len(pages)==marker['pages_read'],'Audit counts mismatch')
    chosen=[r for r in queue if r['priority']=='P1_DATED_LOCATION_SIGNALS'][:limit]
    require(chosen,'No P1 reports'); require(not out.exists(),f'Output exists: {out}')
    out.mkdir(parents=True); rows=[]
    for i,r in enumerate(chosen,1):
        digest=r['sha256']; rel=r['canonical_path']; src=root/RAW/rel
        require(sha(src)==digest,f'PDF changed: {rel}')
        flags={int(x['page_number']):x for x in pages if x['sha256']==digest}
        name=f'{i:02d}_{src.stem}_{digest[:8]}.txt'; dest=out/name
        with pymupdf.open(src) as doc:
            require(len(doc)==int(r['page_count']) and set(flags)==set(range(1,len(doc)+1)),f'Page mismatch: {rel}')
            with dest.open('w',encoding='utf-8') as f:
                f.write(f'SOURCE: {rel}\nSHA256: {digest}\nText only; verify tables against PDF.\n')
                for j,page in enumerate(doc,1):
                    a=flags[j]; f.write(f'\n===== ORIGINAL PDF PAGE {j} | strong={a["strong_signal"]} candidate={a["candidate"]} low_text={a["low_text"]} =====\n')
                    f.write(page.get_text('text',sort=True)+'\n')
        rows.append(dict(packet=name,source=rel,pdf_sha256=digest,pages=r['page_count'],strong_pages=r['strong_signal_pages'],packet_sha256=sha(dest),bytes=dest.stat().st_size))
        print(f'{i}/{len(chosen)} {name} | {r["page_count"]} pages',flush=True)
    with (out/'packet_manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    require(len(read(out/'packet_manifest.csv'))==len(rows),'Manifest readback failed')
    result=dict(status='PASS_TEXT_PACKETS',reports=len(rows),pages=sum(int(r['pages']) for r in rows),approved_training_labels=0,ocr_performed=False,manifest_sha256=sha(out/'packet_manifest.csv'))
    (out/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2)); return result

def self_test():
    with tempfile.TemporaryDirectory() as t:
        root=Path(t); (root/RAW).mkdir(parents=True)
        with pymupdf.open() as d:
            d.new_page().insert_text((50,50),'Slide No. MZ/AZL/84A10/2024/069\nLatitude 23.7 Longitude 92.7\nHistory 28.05.2024 Rainfall')
            d.new_page().insert_text((50,50),'Continuation of table'); d.save(root/RAW/'test.pdf')
        audit(root)

import pandas as pd

queue_path = (
    root / "data" / "processed" / "dynamic"
    / "gsi_report_collection_audit_v1"
    / "report_review_queue.csv"
)

queue = pd.read_csv(queue_path)

print("Synthetic queue columns:", queue.columns.tolist())
print(queue.to_string(index=False))
        txt=next((root/OUT).glob('*.txt')).read_text(encoding='utf-8'); assert 'ORIGINAL PDF PAGE 2' in txt and 'Continuation of table' in txt
    print('Synthetic audit checksum, page references, continuation text and packet manifest: PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--limit',type=int,default=12); p.add_argument('--self-test',action='store_true'); a=p.parse_args(); require(a.limit>0,'Limit must be positive'); self_test() if a.self_test else run(a.root,a.limit)

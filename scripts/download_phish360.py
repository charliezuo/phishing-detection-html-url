"""Download only author-linked public Parquet data; local pins are not upstream hashes."""
import sys,json,hashlib
from pathlib import Path
from html.parser import HTMLParser
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root/'work/runtime'),str(root/'src')]
import httpx
from dataio import tls_context,sha_file
folder=root/'data/raw/phish360';folder.mkdir(parents=True,exist_ok=True)
files=[('Phish360_legit.parquet','1nsiCIAZoBOSs9bEEXq78Nveu6Q90SLzr'),('Phish360_phish.parquet','1RVVwm0dwBvKzTenV4nnMbBEp60IYeMUO')]
PINS={'Phish360_legit.parquet':(500062998,'03be48554be83838c0117a2cc1a168a55726a4194bf13eafae9315b302fcf442'),
      'Phish360_phish.parquet':(137932113,'a51994803125dd560ec27b0541f969c22ee2477dfa3f8f12262e3d68cdbca788')}
class Form(HTMLParser):
 def __init__(self):super().__init__();self.action=None;self.fields={}
 def handle_starttag(self,t,a):
  d=dict(a)
  if t=='form' and d.get('id')=='download-form':self.action=d.get('action')
  if t=='input' and d.get('type')=='hidden' and d.get('name'):self.fields[d['name']]=d.get('value','')
def one(item):
 name,id=item;dest=folder/name;receipt=dest.with_suffix('.json')
 if dest.exists() and receipt.exists():
  j=json.loads(receipt.read_text(encoding='utf-8'))
  if (dest.stat().st_size,sha_file(dest))!=PINS[name] or j['sha256']!=PINS[name][1]:raise ValueError('Pinned source changed')
  return j
 with httpx.Client(verify=tls_context(),timeout=httpx.Timeout(180,connect=30),follow_redirects=True) as c:
  url='https://drive.google.com/uc';params={'export':'download','id':id}
  for attempt in range(2):
   with c.stream('GET',url,params=params) as v:
    v.raise_for_status()
    if 'text/html' in v.headers.get('content-type',''):
     text=v.read().decode('utf-8');form=Form();form.feed(text)
     if not form.action or httpx.URL(form.action).host!='drive.usercontent.google.com' or form.fields.get('id')!=id:raise ValueError('Dataset download needs manual access; no challenge bypass')
     url=form.action;params=form.fields;continue
    digest=hashlib.sha256();size=0;temp=dest.with_suffix('.partial')
    with temp.open('wb') as output:
     for block in v.iter_bytes(1024*1024):
      size+=len(block)
      if size>700*1024**2:raise ValueError('Source file exceeds700MiB budget')
      output.write(block);digest.update(block)
    if (size,digest.hexdigest())!=PINS[name]:raise ValueError('Downloaded data differs from locally pinned first retrieval')
    temp.replace(dest)
    j=dict(name=name,drive_id=id,bytes=size,sha256=digest.hexdigest(),hash_provenance='locally pinned first retrieval over HTTPS; no published upstream SHA asserted',source='https://github.com/almakhamreh/Multimodal-Phishing-Benchmarks',purpose='noncommercial lab research; cite CrossPhire2026; raw redistribution not authorized')
    receipt.write_text(json.dumps(j,indent=2),encoding='utf-8');print('Pinned download:',name,size,digest.hexdigest(),flush=True);return j
 raise ValueError('Download did not complete')
with ThreadPoolExecutor(max_workers=2) as pool:records=list(pool.map(one,files))
(folder/'source_manifest.json').write_text(json.dumps(dict(dataset='Phish360',files=records,author_source='https://web.cs.hacettepe.edu.tr/~selman/phish360-dataset/',license_scope='Academic research and paper attribution; keep raw data private'),indent=2),encoding='utf-8')
print('Phish360 downloads complete',flush=True)

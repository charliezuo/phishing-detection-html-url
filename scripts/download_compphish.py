"""Download the official version archive, verifying only the pinned URL/HTML data files; never runs upstream code."""
import sys,json,zipfile,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root/'work/runtime'),str(root/'src')]
import httpx
from dataio import tls_context,sha_file
plan=json.loads((root/'artifacts/models/compphish_external_v1/evaluation_plan.json').read_text(encoding='utf-8'))
directory=root/'data/raw/compphish_v4';directory.mkdir(parents=True,exist_ok=True)
archive=directory/'CompPhish_v4_source.zip'
if not archive.exists():
 temp=archive.with_suffix('.partial');size=0
 with httpx.Client(verify=tls_context(),timeout=httpx.Timeout(180,connect=30),follow_redirects=True) as c:
  with c.stream('GET','https://data.mendeley.com/public-api/zip/fmbs4kp9wz/download/4') as response:
   response.raise_for_status()
   if response.url.scheme!='https':raise ValueError('NonHTTPS redirect')
   with temp.open('wb') as output:
    for block in response.iter_bytes(1024*1024):
     size+=len(block)
     if size>1024**3:raise ValueError('Version archive exceeds1GiB bound')
     output.write(block)
     if size%(128*1024**2)==0:print('Downloaded MiB',size//1024**2,flush=True)
 temp.replace(archive)
 print('Downloaded version archive:',size,flush=True)
with zipfile.ZipFile(archive) as z:
 print('Version archive names:',z.namelist(),flush=True)
 for item in plan['files']:
  dest=directory/item['name']
  if dest.exists() and sha_file(dest)==item['sha256']:continue
  names=[n for n in z.namelist() if Path(n).name==item['name']]
  if len(names)!=1:raise ValueError('Required version file absent or ambiguous')
  if z.getinfo(names[0]).file_size!=item['bytes']:raise ValueError('Pinned inner size differs')
  digest=hashlib.sha256()
  with z.open(names[0]) as source,dest.with_suffix('.partial').open('wb') as output:
   for block in iter(lambda:source.read(1024*1024),b''):output.write(block);digest.update(block)
  if digest.hexdigest()!=item['sha256']:raise ValueError('Pinned inner SHA differs')
  dest.with_suffix('.partial').replace(dest)
  print('Verified pinned data file:',dest.name,flush=True)
print('Required CompPhish files ready.')

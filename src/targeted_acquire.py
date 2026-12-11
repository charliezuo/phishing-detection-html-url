"""Bounded public SSO archive and platform-curated demo acquisition; static data only."""
import base64
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import time
from urllib.parse import urljoin,urlsplit
import httpx
import pandas as pd
from dataio import tls_context,sha_file
from diverse_extract import dump

STAGE='targeted_benign_v5'
PROVIDER_ROOTS={'google.com','apple.com','facebook.com','microsoftonline.com','microsoft.com','live.com','linkedin.com','github.com','twitter.com','x.com','baidu.com','qq.com','weibo.com','weixin.qq.com'}
HOSTED_ROOTS={'vercel.app','netlify.app','pages.dev','github.io','hf.space','streamlit.app','readthedocs.io','web.app','firebaseapp.com','onrender.com','run.app','glitch.me','surge.sh','codesandbox.io','stackblitz.io'}

def under(host,roots):return any(host==r or host.endswith('.'+r) for r in roots)

class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.current=None
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='a':self.current=[a.get('href',''),''];self.links.append(self.current)
    def handle_data(self,data):
        if self.current is not None:self.current[1]+=data
    def handle_endtag(self,tag):
        if tag=='a':self.current=None

def demo_urls(text):
    # Decode string quoting only. Never execute catalog scripts / captured scripts.
    for _ in range(2):text=text.replace('\\"','"')
    found=re.findall(r'"demoUrl"\s*:\s*"([^"<>]+)"',text)
    parser=Links();parser.feed(text)
    found += [u for u,label in parser.links if 'view demo' in label.lower() or 'live demo' in label.lower()]
    found += re.findall(r'\[(?:View|Live) [Dd]emo\]\((https://[^)\s]+)\)',text)
    return sorted({u.replace('\\/','/').replace('\\u0026','&') for u in found if u.startswith('https://') and under(urlsplit(u).hostname or '',HOSTED_ROOTS)})

def get_cached(root,name,url,params=None,cap=32*1024**2):
    """First retrieval pinned locally; future runs require matching receipts."""
    directory=root/'data/raw'/STAGE;directory.mkdir(parents=True,exist_ok=True)
    path=directory/name;receipt=path.with_suffix(path.suffix+'.json')
    request=dict(url=url,params=params or {})
    if path.exists() and receipt.exists():
        pin=json.loads(receipt.read_text(encoding='utf-8'))
        if pin['request']!=request or pin['sha256']!=sha_file(path):raise ValueError('Pinned capture changed: '+name)
        return path.read_bytes(),pin
    for attempt in range(2):
        try:
            with httpx.Client(verify=tls_context(),timeout=httpx.Timeout(45,connect=15),follow_redirects=True,
                    headers={'User-Agent':'Mozilla/5.0 (compatible; PhishingAdversarialLab/0.5)','Accept':'text/html,application/json;q=0.9,*/*;q=0.8'}) as client:
                with client.stream('GET',url,params=params) as response:
                    response.raise_for_status();blocks=[];size=0
                    for block in response.iter_bytes(262144):
                        size+=len(block)
                        if size>cap:raise ValueError('Capture exceeds byte bound')
                        blocks.append(block)
                    payload=b''.join(blocks)
                    pin=dict(request=request,sha256=hashlib.sha256(payload).hexdigest(),bytes=len(payload),
                        final_url=str(response.url),content_type=response.headers.get('content-type',''),
                        hash_provenance='locally pinned first public HTTPS retrieval; not a published upstream checksum')
            path.write_bytes(payload);dump(receipt,pin)
            return payload,pin
        except (httpx.HTTPError,OSError) as error:
            if isinstance(error,httpx.HTTPStatusError) and error.response.status_code not in [429,500,502,503,504]:raise
            if attempt:raise
            time.sleep(1)

def sso_documents(har,origin):
    """Retain only successful official IdP HTML bodies, never headers/cookies/POST data."""
    records=[]
    for i,entry in enumerate(har.get('log',{}).get('entries',[])):
        url=entry.get('request',{}).get('url','');response=entry.get('response',{});content=response.get('content',{})
        if response.get('status')!=200 or 'html' not in content.get('mimeType','').lower():continue
        p=urlsplit(url)
        if p.scheme!='https' or not under(p.hostname or '',PROVIDER_ROOTS):continue
        body=content.get('text')
        if not isinstance(body,str) or not body.strip():continue
        if content.get('encoding')=='base64':body=base64.b64decode(body,validate=True).decode('utf-8',errors='replace')
        if len(body.encode('utf-8'))>8*1024**2:continue
        if not re.search(r'(?i)<(?:html|body|form|div)\b',body):continue
        records.append(dict(url=url,html=body,source_kind='sso_provider_html',source_sso_flow=1,
            source_hosted_demo=0,source_context=origin,har_entry=i,label_basis='official identity-provider response inside a recorded public SSO landscape flow; not a claim of secure SSO configuration'))
    return records

def acquire_sso(root):
    directory=root/'data/raw'/STAGE;errors=[];tasks=[]
    for offset in range(0,351,50):
        payload,pin=get_cached(root,f'sso_tasks_{offset:04d}.json','https://sso-monitor.me/api/tasks/',
            dict(tag_name='ground-truth-2023-06-13',list_id='tranco_6Z2X',limit=50,offset=offset),cap=24*1024**2)
        j=json.loads(payload)
        if not j.get('success'):raise ValueError('Public archive query failed')
        tasks+=j['data']['result']
    # At most one HAR per IdP per service; order and bounds do not depend on scores.
    objects=[];seen=set()
    for task in tasks:
        result=task.get('landscape_analysis_tres',{}).get('landscape_analysis_result',{})
        per_service=set()
        for idp in result.get('recognized_idps',[]):
            ref=(idp.get('idp_har') or {}).get('data',{});provider=idp.get('idp_name')
            if provider in per_service or not ref.get('bucket_name') or not ref.get('object_name'):continue
            per_service.add(provider);identity=(ref['bucket_name'],ref['object_name'])
            if identity in seen:continue
            seen.add(identity);objects.append(dict(ref=ref,context=task['domain'],provider=provider))
    # Fixed seeded ordering gives coverage over services rather than just rank order.
    import random
    random.Random(20261210).shuffle(objects);objects=objects[:300]
    dump(directory/'sso_object_plan.json',objects)
    records=[]
    def one(item):
        ref=item['ref'];identity=hashlib.sha256((ref['bucket_name']+'\0'+ref['object_name']).encode()).hexdigest()[:24]
        try:
            payload,pin=get_cached(root,'sso_har_'+identity+'.json','https://sso-monitor.me/api/object/',
                dict(bucket_name=ref['bucket_name'],object_name=ref['object_name']),cap=32*1024**2)
            rows=sso_documents(json.loads(payload),item['context'])
            for row in rows:row.update(source_id='sso:'+identity+':'+str(row['har_entry']),source_file='sso_har_'+identity+'.json',
                source_sha256=pin['sha256'],source_provider=item['provider'])
            return rows,None
        except Exception as e:return [],dict(source='sso',source_id=identity,reason=type(e).__name__)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,future in enumerate(as_completed([pool.submit(one,item) for item in objects]),1):
            rows,error=future.result();records+=rows
            if error:errors.append(error)
            if i%25==0:print('SSO archive objects',i,'/',len(objects),'HTML captures',len(records),flush=True)
    return records,errors,dict(tasks=len(tasks),selected_har_objects=len(objects),archive_tag='ground-truth-2023-06-13')

def acquire_hosted(root):
    catalogs=['https://vercel.com/templates']+[f'https://vercel.com/templates/page/{i}' for i in range(2,21)]
    catalogs+=['https://www.netlify.com/templates/']
    seeds={};errors=[]
    def catalog(url):
        key=hashlib.sha256(url.encode()).hexdigest()[:20]
        try:
            payload,pin=get_cached(root,'catalog_'+key+'.html',url,cap=8*1024**2)
            text=payload.decode('utf-8',errors='replace');parser=Links();parser.feed(text)
            parser.links += [(m,'') for m in re.findall(r'\]\((/templates/[^)\s]+)\)',text)]
            templates=[urljoin(url,href) for href,label in parser.links if re.match(r'^/templates/(?!page/)[^/?#]+/[^?#]+',href)]
            if 'netlify.com' in url:templates=[urljoin(url,href) for href,label in parser.links if re.fullmatch(r'/templates/[^/?#]+/?',href)]
            return url,demo_urls(text),sorted(set(templates)),None
        except Exception as e:return url,[],[],dict(source='hosted_catalog',reason=type(e).__name__)
    templates=set()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for url,urls,links,error in pool.map(catalog,catalogs):
            for u in urls:seeds.setdefault(u,url)
            templates.update(links)
            if error:errors.append(error)
    # Catalog pages sometimes omit demo URLs; consult a bounded set of their linked details.
    with ThreadPoolExecutor(max_workers=3) as pool:
        for url,urls,_,error in pool.map(catalog,sorted(templates)[:180]):
            for u in urls:seeds.setdefault(u,url)
            if error:errors.append(error)
    print('Platform-catalog hosted seeds',len(seeds),flush=True)
    records=[]
    def capture(item):
        url,provenance=item;identity=hashlib.sha256(url.encode()).hexdigest()[:24]
        try:
            payload,pin=get_cached(root,'hosted_'+identity+'.html',url,cap=8*1024**2)
            if 'html' not in pin['content_type'].lower():raise ValueError('Non-HTML demo')
            if not under(urlsplit(pin['final_url']).hostname or '',HOSTED_ROOTS):raise ValueError('Demo left hosted surface')
            text=payload.decode('utf-8',errors='replace')
            if not re.search(r'(?i)<(?:html|body|form|div)\b',text):raise ValueError('No markup')
            return dict(url=pin['final_url'],html=text,source_kind='platform_curated_hosted_demo',source_sso_flow=0,
                source_hosted_demo=1,source_context=provenance,source_id='hosted:'+identity,source_file='hosted_'+identity+'.html',
                source_sha256=pin['sha256'],source_provider=urlsplit(pin['final_url']).hostname,
                label_basis='live demo explicitly linked from Vercel/Netlify curated template catalog; weak research label, not domain reputation'),None
        except Exception as e:return None,dict(source='hosted_capture',source_id=identity,reason=type(e).__name__)
    dump(root/'data/raw'/STAGE/'hosted_seed_plan.json',[dict(url=u,source=s) for u,s in sorted(seeds.items())])
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,(row,error) in enumerate(pool.map(capture,sorted(seeds.items())),1):
            if row:records.append(row)
            if error:errors.append(error)
            if i%20==0:print('Hosted captures',i,'/',len(seeds),'usable',len(records),flush=True)
    return records,errors,dict(catalog_pages=len(catalogs),template_details=min(len(templates),180),demo_seeds=len(seeds))

def acquire(root):
    root=Path(root);directory=root/'data/raw'/STAGE;directory.mkdir(parents=True,exist_ok=True)
    # Sources proceed independently; every response is archived with a checksum.
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(acquire_sso,root),pool.submit(acquire_hosted,root)]
        values=[future.result() for future in futures]
    rows=[r for records,errors,meta in values for r in records]
    frame=pd.DataFrame(rows).sort_values('source_id').drop_duplicates('source_id').reset_index(drop=True)
    path=directory/'private_captures.parquet';frame.to_parquet(path,index=False)
    errors=[e for records,errors,meta in values for e in errors]
    dump(directory/'acquisition_audit.json',dict(rows=len(frame),by_kind={str(k):int(v) for k,v in frame.source_kind.value_counts().items()},
        sources=[v[2] for v in values],failures=errors,captures_sha256=sha_file(path),driver_sha256=sha_file(Path(__file__)),
        source_links=['https://sso-monitor.me/','https://sso-monitor.me/openapi.json','https://vercel.com/templates','https://www.netlify.com/templates/'],
        raw_redistribution=False,notes='Capture URLs/HTML and HAR archives remain private. Benignness is a provenance-based research assumption; SSO archive does not supply anti-phishing ground truth. No authentication, form submission or script execution performed.'))
    print('Targeted acquisitions complete',len(frame),'failures',len(errors),flush=True)

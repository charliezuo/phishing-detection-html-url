"""Offline, dated domain popularity evidence; no URL visit or benign override."""
from datetime import datetime,timezone
from functools import lru_cache
import hashlib
import ipaddress
import json
import math
from pathlib import Path
import re
import sqlite3
import threading
from urllib.parse import parse_qsl,unquote,urlsplit

import idna
import tldextract

PRIVATE=tldextract.TLDExtract(suffix_list_urls=(),cache_dir=None,include_psl_private_domains=True)
ICANN=tldextract.TLDExtract(suffix_list_urls=(),cache_dir=None,include_psl_private_domains=False)
REPUTATION_FEATURES=['rep_listed','rep_popularity','rep_exact_host_match','rep_site_domain_match',
                     'rep_private_suffix','rep_shared_content_surface','rep_external_redirect_hint']
SHARED_HOSTS=frozenset(['docs.google.com','drive.google.com','sites.google.com','storage.googleapis.com',
    'firebasestorage.googleapis.com','forms.gle'])
# GCS also serves user objects at BUCKET_NAME.storage.googleapis.com.
# https://docs.cloud.google.com/storage/docs/request-endpoints
SHARED_ROOTS=frozenset(['googleusercontent.com','storage.googleapis.com'])
REDIRECT_KEYS=frozenset(['url','u','q','target','next','redirect','redirect_uri','redirect_url',
    'continue','dest','destination','return','return_url'])


def checksum(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def utc(value):
    if isinstance(value,datetime):moment=value
    else:moment=datetime.fromisoformat(str(value).replace('Z','+00:00'))
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)


def normalize_domain(host):
    host=str(host or '').lower()
    if host.endswith('..'):return None
    host=host.rstrip('.')
    try:ipaddress.ip_address(host);return host
    except ValueError:pass
    # Builtin IDNA2003 merges distinct browser hosts such as faß.de/fass.de.
    # Match WHATWG's nontransitional UTS46 domain conversion instead.
    try:host=idna.encode(host,uts46=True,transitional=False,std3_rules=True).decode('ascii').rstrip('.')
    except (UnicodeError,idna.IDNAError):return None
    if not host or len(host)>253:return None
    labels=host.split('.')
    if any(not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?',label) for label in labels):return None
    return host


def parsed_host(url):
    try:
        value=str(url or '').strip()
        # Browsers treat backslashes as separators in special-scheme URLs;
        # urlsplit can instead interpret their prefix as userinfo. Do not give
        # popularity to an ambiguously parsed destination.
        if '\\' in value:return None,None
        if re.match(r'^[A-Za-z][A-Za-z0-9+.-]*:',value) and '://' not in value:
            # Reject mailto/javascript/etc.; a bare hostname:port remains supported.
            if not re.match(r'^[^/?#:]+:\d+(?:[/?#]|$)',value):return None,None
        parsed=urlsplit(value if '://' in value else 'https:'+value if value.startswith('//') else 'https://'+value)
        if parsed.scheme.lower() not in ('http','https'):return None,None
        _=parsed.port
        host=normalize_domain(parsed.hostname)
        return parsed,host
    except (ValueError,UnicodeError):return None,None


class SQLiteRanks:
    def __init__(self,path):
        uri=Path(path).resolve().as_uri()+'?mode=ro&immutable=1'
        self.connection=sqlite3.connect(uri,uri=True,check_same_thread=False)
        self.connection.execute('PRAGMA cache_size=-2048')
        self.lock=threading.Lock()

    @lru_cache(maxsize=32768)
    def get(self,domain):
        with self.lock:row=self.connection.execute('SELECT rank FROM domains WHERE domain=?',(domain,)).fetchone()
        return int(row[0]) if row else None


class DomainReputation:
    def __init__(self,ranks,metadata):
        self.ranks=ranks
        self.metadata=metadata
        self.generated_at=utc(metadata['snapshot_generated_at'])

    @classmethod
    def from_ranks(cls,ranks,snapshot_generated_at='2024-07-01T22:00:00+00:00'):
        normalized={}
        for key,value in ranks.items():
            domain=normalize_domain(key)
            if not domain or isinstance(value,bool) or not isinstance(value,int) or value<1:raise ValueError('Invalid domain/rank fixture')
            normalized[domain]=min(normalized.get(domain,value),value)
        return cls(normalized,dict(snapshot_generated_at=snapshot_generated_at,source='in-memory fixture'))

    @classmethod
    def from_snapshot(cls,directory,capture_cutoff=None):
        directory=Path(directory)
        metadata=json.loads((directory/'snapshot_manifest.json').read_text(encoding='utf-8'))
        if metadata.get('schema_version')!=1:raise ValueError('Unsupported reputation snapshot schema')
        # Reject invalid chronology before opening SQLite, including on Windows
        # where an abandoned connection can keep an unusable snapshot locked.
        generated_at=utc(metadata['snapshot_generated_at'])
        if capture_cutoff is not None and generated_at>=utc(capture_cutoff):
            raise ValueError('Reputation snapshot must predate the capture timestamp')
        database=directory/'ranks.sqlite'
        if checksum(database)!=metadata['sqlite_sha256']:raise ValueError('Reputation lookup checksum differs')
        return cls(SQLiteRanks(database),metadata)

    def assert_before(self,capture_time):
        if self.generated_at>=utc(capture_time):raise ValueError('Reputation snapshot must predate the capture timestamp')

    def features(self,url):
        return self.describe(url)['features']

    def describe(self,url):
        parsed,host=parsed_host(url)
        features=dict.fromkeys(REPUTATION_FEATURES,0)
        info=dict(host=host,site_domain=None,matched_domain=None,rank=None,match_scope='unknown',
                  exclusion_reason='malformed_url',features=features)
        if not host:return info
        try:ipaddress.ip_address(host);info['exclusion_reason']='ip_host';return info
        except ValueError:pass
        extracted=PRIVATE(host)
        site=extracted.top_domain_under_public_suffix or host
        shared=host in SHARED_HOSTS or any(host==root or host.endswith('.'+root) for root in SHARED_ROOTS)
        features['rep_private_suffix']=int(extracted.is_private)
        features['rep_shared_content_surface']=int(shared)
        features['rep_external_redirect_hint']=int(self._external_redirect(parsed,site))
        info.update(site_domain=site,exclusion_reason='shared_content_surface' if shared else 'unlisted')
        # A ranked hosting/identity provider is not a positive match for an unranked tenant.
        if shared:return info
        rank=self.ranks.get(host)
        matched=host if rank is not None else None
        scope='exact_host'
        if rank is None and site!=host:
            rank=self.ranks.get(site)
            matched=site if rank is not None else None
            scope='site_domain'
        if rank is not None:
            features.update(rep_listed=1,rep_popularity=max(0.,min(1.,1-math.log10(rank)/6)),
                            rep_exact_host_match=int(scope=='exact_host'),rep_site_domain_match=int(scope=='site_domain'))
            info.update(matched_domain=matched,rank=int(rank),match_scope=scope,exclusion_reason=None)
        return info

    @staticmethod
    def _external_redirect(parsed,site):
        if parsed.query.count('&')>=10000:return False
        try:pairs=parse_qsl(parsed.query,keep_blank_values=True,max_num_fields=10000)
        except ValueError:return False
        for key,value in pairs:
            if key.lower() not in REDIRECT_KEYS:continue
            for _ in range(2):
                if value.lower().startswith(('https://','http://','//')):break
                value=unquote(value)
            if not value.lower().startswith(('https://','http://','//')):continue
            _,host=parsed_host(value)
            if host and (PRIVATE(host).top_domain_under_public_suffix or host)!=site:return True
        return False

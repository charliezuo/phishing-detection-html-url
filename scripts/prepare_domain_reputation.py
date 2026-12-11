"""Pin a historical Tranco list and atomically finish its local rank index.

The manifest is the commit marker: an interrupted build without one is retried
using new temporary files. A committed snapshot is verified, never overwritten.
Run one builder per snapshot directory at a time.
"""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import shutil
import sqlite3
import sys
from urllib.parse import urlsplit
from uuid import uuid4
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import httpx
import idna
from dataio import tls_context
from domain_reputation import normalize_domain,checksum,utc

MAX_BYTES=64*1024**2
EXPECTED_ROWS=1000000


def _normalization_metadata():
    return dict(domain_normalization='idna-uts46-nontransitional-std3-v1',
        idna_version=idna.__version__,
        domain_normalizer_source_sha256=checksum(Path(__file__).resolve().parents[1]/'src/domain_reputation.py'))


def _write_report(manifest):
    report=ROOT/'artifacts/reports/domain_reputation_snapshot.json'
    report.parent.mkdir(parents=True,exist_ok=True)
    temporary_report=report.with_suffix('.json.tmp')
    temporary_report.write_text(json.dumps(manifest,indent=2),encoding='utf-8');temporary_report.replace(report)


@contextmanager
def _stage_directory(parent):
    # pathlib's default permissions avoid Windows' restrictive tempfile ACLs.
    stage=parent/('.build-'+uuid4().hex)
    stage.mkdir()
    try:yield stage
    finally:
        if stage.resolve().parent!=parent.resolve():raise ValueError('Staging cleanup escaped snapshot directory')
        shutil.rmtree(stage)


def _validate_download_url(value,list_id):
    if not isinstance(value,str):raise ValueError('Missing ranking download URL')
    parsed=urlsplit(value)
    if (parsed.scheme!='https' or parsed.hostname!='tranco-list.eu' or parsed.port not in (None,443)
        or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment
        or parsed.path.rstrip('/')!='/download/'+list_id+'/1000000'):
        raise ValueError('Unexpected Tranco ranking download endpoint')
    return value


def _validate_metadata(metadata,snapshot_date):
    if not isinstance(metadata,dict) or metadata.get('available') is not True or metadata.get('failed'):
        raise ValueError('Requested daily ranking is unavailable')
    config=metadata.get('configuration')
    if (not isinstance(config,dict) or config.get('endDate')!=snapshot_date
        or config.get('isDailyList') is not True or str(config.get('listPrefix'))!='1000000'):
        raise ValueError('Ranking configuration is not the requested daily top-million list')
    list_id=metadata.get('list_id')
    if not isinstance(list_id,str) or not re.fullmatch(r'[A-Za-z0-9]{5,32}',list_id):
        raise ValueError('Invalid Tranco list identifier')
    try:created=utc(metadata['created_on'])
    except (KeyError,TypeError,ValueError) as error:raise ValueError('Invalid ranking generation time') from error
    if created.date().isoformat()!=snapshot_date:
        raise ValueError('Ranking generation date differs from requested snapshot')
    _validate_download_url(metadata.get('download'),list_id)
    return metadata


def _download(client,url,list_id,destination):
    # Validate every redirect before sending another request; an unexpected
    # storage service or endpoint requires a deliberate source-policy update.
    for redirect in range(6):
        _validate_download_url(url,list_id)
        with client.stream('GET',url,follow_redirects=False) as response:
            if response.is_redirect:
                if redirect==5:raise ValueError('Too many ranking download redirects')
                location=response.headers.get('location')
                if not location:raise ValueError('Ranking redirect has no destination')
                url=str(response.url.join(location))
                continue
            response.raise_for_status()
            declared=response.headers.get('content-length')
            if declared is not None:
                try:declared=int(declared)
                except ValueError as error:raise ValueError('Invalid ranking Content-Length') from error
                if declared<0 or declared>MAX_BYTES:raise ValueError('Ranking download exceeds 64 MiB budget')
            size=0
            with destination.open('wb') as target:
                for block in response.iter_bytes(chunk_size=1024*1024):
                    size+=len(block)
                    if size>MAX_BYTES:raise ValueError('Ranking download exceeds 64 MiB budget')
                    target.write(block)
            if not size:raise ValueError('Empty ranking download')
            return


def _prepare_csv(download,csv_path):
    with download.open('rb') as source:magic=source.read(2)
    if magic!=b'PK':
        shutil.copyfile(download,csv_path)
        return
    with zipfile.ZipFile(download) as archive:
        members=[member for member in archive.infolist() if not member.is_dir()]
        if len(members)!=1 or members[0].file_size>MAX_BYTES:
            raise ValueError('Ranking ZIP must contain one CSV of at most 64 MiB')
        size=0
        # Never extract an archive pathname to disk.
        with archive.open(members[0]) as source,csv_path.open('wb') as target:
            while block:=source.read(1024*1024):
                size+=len(block)
                if size>MAX_BYTES:raise ValueError('Expanded ranking exceeds 64 MiB budget')
                target.write(block)


def _build_index(csv_path,database):
    connection=sqlite3.connect(database)
    try:
        connection.execute('CREATE TABLE domains(domain TEXT PRIMARY KEY,rank INTEGER NOT NULL) WITHOUT ROWID')
        rows=0;invalid=0;batch=[]
        with csv_path.open(encoding='utf-8-sig',newline='') as source:
            for fields in csv.reader(source):
                if len(fields)!=2:raise ValueError('Ranking CSV must have exactly two fields per row')
                try:rank=int(fields[0])
                except ValueError as error:raise ValueError('Non-integer ranking row') from error
                rows+=1
                if rank!=rows or not 1<=rank<=EXPECTED_ROWS:
                    raise ValueError('Ranking CSV is not an ordered top-million list')
                domain=normalize_domain(fields[1].strip())
                if not domain:invalid+=1;continue
                batch.append((domain,rank))
                if len(batch)==10000:
                    connection.executemany('INSERT INTO domains VALUES(?,?) ON CONFLICT(domain) DO UPDATE SET rank=min(rank,excluded.rank)',batch);batch=[]
        if batch:connection.executemany('INSERT INTO domains VALUES(?,?) ON CONFLICT(domain) DO UPDATE SET rank=min(rank,excluded.rank)',batch)
        if rows!=EXPECTED_ROWS:raise ValueError('Ranking CSV does not contain exactly one million rows')
        count=connection.execute('SELECT count(*) FROM domains').fetchone()[0]
        connection.commit();connection.execute('VACUUM')
        if connection.execute('PRAGMA integrity_check').fetchone()[0]!='ok':
            raise ValueError('Generated ranking index failed SQLite integrity check')
        return rows,invalid,count
    finally:connection.close()


def _verify_existing(directory,snapshot_date):
    saved=json.loads((directory/'snapshot_manifest.json').read_text(encoding='utf-8'))
    if saved.get('schema_version')!=1 or saved.get('date')!=snapshot_date:
        raise ValueError('Existing reputation snapshot schema/date differs')
    config=saved.get('configuration',{})
    if config.get('endDate')!=snapshot_date or str(config.get('listPrefix'))!='1000000':
        raise ValueError('Existing reputation snapshot configuration differs')
    for filename,key in [('ranks.sqlite','sqlite_sha256'),('top-1m.csv','csv_sha256'),('download.bin','download_sha256')]:
        if checksum(directory/filename)!=saved.get(key):
            raise ValueError('Existing reputation snapshot checksum differs: '+filename)
    print('Verified existing reputation snapshot:',saved['list_id'],flush=True)
    return directory


def prepare(date='20240701'):
    snapshot_date=datetime.strptime(date,'%Y%m%d').date().isoformat()
    directory=ROOT/'data/reputation'/('tranco_'+date)
    directory.mkdir(parents=True,exist_ok=True)
    manifest_path=directory/'snapshot_manifest.json'
    if manifest_path.exists():return _verify_existing(directory,snapshot_date)
    metadata_url='https://tranco-list.eu/api/lists/date/'+date
    # All parsing and indexing occur away from final paths. A partial build
    # cannot leave a SQLite table that prevents the next run from retrying.
    with _stage_directory(directory) as stage:
        download=stage/'download.bin';csv_path=stage/'top-1m.csv';database=stage/'ranks.sqlite'
        with httpx.Client(verify=tls_context(),timeout=120,follow_redirects=False) as client:
            response=client.get(metadata_url);response.raise_for_status()
            metadata=_validate_metadata(response.json(),snapshot_date)
            url=metadata['download']
            _download(client,url,metadata['list_id'],download)
        _prepare_csv(download,csv_path)
        rows,invalid,count=_build_index(csv_path,database)
        manifest=dict(schema_version=1,source='Tranco popularity ranking, not a security reputation verdict',
            date=snapshot_date,list_id=metadata['list_id'],permalink='https://tranco-list.eu/list/'+metadata['list_id'],
            metadata_url=metadata_url,download_url=url,snapshot_generated_at=utc(metadata['created_on']).isoformat(),
            retrieved_at_utc=datetime.now(timezone.utc).isoformat(),configuration=metadata['configuration'],
            input_rows=rows,usable_domain_rows=count,invalid_domains_skipped=invalid,
            download_sha256=checksum(download),csv_sha256=checksum(csv_path),sqlite_sha256=checksum(database),
            sqlite_bytes=database.stat().st_size,**_normalization_metadata(),
            attribution='Le Pochat et al., Tranco, NDSS 2019; cite this permanent list ID.',
            terms_reference='https://tranco-list.eu/',
            licensing_note='Provider terms include attribution/share-alike/non-commercial components; no blanket commercial-use or redistribution permission is asserted. Raw ranking/index stay local.')
        staged_manifest=stage/'snapshot_manifest.json'
        staged_manifest.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        if manifest_path.exists():return _verify_existing(directory,snapshot_date)
        for source in (download,csv_path,database):source.replace(directory/source.name)
        staged_manifest.replace(manifest_path)
    _write_report(manifest)
    print(json.dumps(manifest,indent=2),flush=True)
    return directory


def reindex_from_csv(date='20240701'):
    """Build a normalized derivative without network or edits to the source."""
    snapshot_date=datetime.strptime(date,'%Y%m%d').date().isoformat()
    source=ROOT/'data/reputation'/('tranco_'+date)
    _verify_existing(source,snapshot_date)
    parent_path=source/'snapshot_manifest.json'
    parent=json.loads(parent_path.read_text(encoding='utf-8'))
    parent_hash=checksum(parent_path)
    directory=ROOT/'data/reputation'/('tranco_'+date+'_uts46')
    directory.mkdir(parents=True,exist_ok=True)
    manifest_path=directory/'snapshot_manifest.json'
    if manifest_path.exists():
        _verify_existing(directory,snapshot_date)
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('derived_from',{}).get('manifest_sha256')!=parent_hash:
            raise ValueError('Derived index belongs to a different source snapshot')
        if manifest.get('domain_normalization')!=_normalization_metadata()['domain_normalization']:
            raise ValueError('Existing derived index uses a different normalizer')
        _write_report(manifest)
        return directory
    with _stage_directory(directory) as stage:
        csv_path=stage/'top-1m.csv';database=stage/'ranks.sqlite'
        for name in ('download.bin','top-1m.csv'):shutil.copyfile(source/name,stage/name)
        print('Reindexing local CSV with UTS46; no network:',directory.name,flush=True)
        rows,invalid,count=_build_index(csv_path,database)
        manifest=dict(parent)
        manifest.update(input_rows=rows,usable_domain_rows=count,invalid_domains_skipped=invalid,
            sqlite_sha256=checksum(database),sqlite_bytes=database.stat().st_size,
            **_normalization_metadata(),index_built_at_utc=datetime.now(timezone.utc).isoformat(),
            derived_from=dict(directory=source.name,manifest_sha256=parent_hash,
                sqlite_sha256=parent['sqlite_sha256'],
                domain_normalization=parent.get('domain_normalization','unrecorded')))
        staged_manifest=stage/'snapshot_manifest.json'
        staged_manifest.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        if manifest_path.exists():raise ValueError('Derived snapshot appeared during build; verify and retry')
        for name in ('download.bin','top-1m.csv','ranks.sqlite'):(stage/name).replace(directory/name)
        staged_manifest.replace(manifest_path)
    _write_report(manifest)
    print(json.dumps(manifest,indent=2),flush=True)
    return directory


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--date',default='20240701')
    parser.add_argument('--reindex-from-csv',action='store_true',help='Rebuild a _uts46 derivative from an existing local snapshot; never downloads or modifies its source')
    args=parser.parse_args()
    (reindex_from_csv if args.reindex_from_csv else prepare)(args.date)

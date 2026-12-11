"""Download bounded public archived SSO and platform-curated hosted examples."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'work/runtime'),str(ROOT/'src')]
from targeted_acquire import acquire
if __name__=='__main__':
    from dataio import sha_file
    d=ROOT/'data/raw/targeted_benign_v5';path=d/'private_captures.parquet';audit=d/'acquisition_audit.json'
    if path.exists() and audit.exists():
        pin=json.loads(audit.read_text(encoding='utf-8'))
        if sha_file(path)!=pin['captures_sha256']:raise ValueError('Completed acquisition checksum differs')
        print('Verified completed source capture cache:',pin['rows'],'rows; no new downloads')
    else:acquire(ROOT)

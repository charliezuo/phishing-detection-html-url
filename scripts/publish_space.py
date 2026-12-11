"""Publish the reviewed CPU V4 app to the project's public Gradio Space."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE = 'mldscz/phishing_detection_html_url'
PROJECT = 'https://github.com/charliezuo/phishing-detection-html-url'


def payload():
    pins = lambda path: [line.strip() for line in path.read_text(encoding='utf-8').splitlines()
                         if line.strip() and not line.lstrip().startswith('#')]
    if pins(ROOT/'deployment/requirements.txt') != pins(ROOT/'model/runtime_requirements.txt'):
        raise ValueError('Flat Space dependency pins differ from the frozen model runtime.')
    files = {name: ROOT / name for name in ['app.py', 'app_backend.py', 'phishing_detector.py',
        'requirements-app.txt', 'requirements-inference.txt', 'MODEL_CARD.md', 'NOTICE', 'LICENSE', 'RELEASE.json']}
    files.update({'README.md': ROOT / 'deployment/README.md',
                  'requirements.txt': ROOT / 'deployment/requirements.txt',
                  'packages.txt': ROOT / 'deployment/packages.txt'})
    release = json.loads((ROOT / 'RELEASE.json').read_text(encoding='utf-8'))
    for relative, entry in release['bundle_files'].items():
        path = ROOT / 'model' / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('Selected V4 bundle differs: ' + relative)
        files['model/' + relative] = path
    if any(not path.is_file() for path in files.values()):
        raise ValueError('Deployment payload is incomplete')
    return files


def publish(api, repo_id=SPACE):
    from huggingface_hub import CommitOperationAdd
    from huggingface_hub.errors import RepositoryNotFoundError
    if api.whoami()['name'] != repo_id.split('/')[0]:
        raise RuntimeError('Authenticated owner differs from the requested Space owner.')
    files = payload()
    try:
        info = api.space_info(repo_id)
    except RepositoryNotFoundError:
        # Explicit free hardware only; never enable billing, subscribe or select an upgraded CPU/GPU.
        api.create_repo(repo_id=repo_id, repo_type='space', private=False, space_sdk='gradio',
                        space_hardware='cpu-basic')
        info = api.space_info(repo_id)
    if info.private or info.sdk != 'gradio':
        raise RuntimeError('Expected the project public Gradio Space; existing visibility/SDK was not changed.')
    existing = set(api.list_repo_files(repo_id, repo_type='space'))
    if existing - {'.gitattributes', 'README.md'}:
        if 'RELEASE.json' not in existing:
            raise RuntimeError('Existing Space contains unrelated files; it was not overwritten.')
        from huggingface_hub import hf_hub_url
        from huggingface_hub.utils import get_session
        response = get_session().get(hf_hub_url(repo_id, 'RELEASE.json', repo_type='space',
                                                revision=info.sha))
        response.raise_for_status()
        release = response.json()
        if release.get('bundle_files') != json.loads((ROOT/'RELEASE.json').read_text())['bundle_files']:
            raise RuntimeError('Existing Space contains a different model release.')
    runtime = api.get_space_runtime(repo_id)
    for hardware in (runtime.hardware, runtime.requested_hardware):
        if hardware is not None and str(getattr(hardware, 'value', hardware)) not in {'cpu-basic', 'zero-a10g'}:
            raise RuntimeError('Existing Space has other hardware; its billing configuration was not changed.')
    commit = api.create_commit(repo_id=repo_id, repo_type='space', parent_commit=info.sha,
        operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=path) for name, path in files.items()],
        commit_message='Deploy frozen V4 LightGBM Gradio CPU app with bounded static URL and HTML inputs')
    return {'space': repo_id, 'url': 'https://huggingface.co/spaces/' + repo_id,
            'commit': commit.oid, 'hardware': str(runtime.requested_hardware or runtime.hardware),
            'inference_device': 'cpu', 'files': len(files)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--space', default=SPACE)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if not args.publish:
        files=payload()
        print(json.dumps({'space': args.space, 'hardware_policy': 'Preserve existing CPU Basic or ZeroGPU; create only CPU Basic', 'public': True,
                          'files': sorted(files), 'bytes': sum(p.stat().st_size for p in files.values())}, indent=2))
        return
    from huggingface_hub import HfApi
    result = publish(HfApi(), args.space)
    (ROOT/'work').mkdir(exist_ok=True)
    (ROOT/'work/space_deployment_receipt.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

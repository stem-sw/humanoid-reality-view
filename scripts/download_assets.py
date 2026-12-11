"""Download pinned external robot assets; add --sonic for the locomotion models."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sonic', action='store_true', help='Also download GEAR-SONIC weights (NVIDIA Open Model License)')
    args = parser.parse_args()
    entries = json.loads((ROOT/'assets/downloads.json').read_text())
    for item in entries:
        if item['path'].endswith('.onnx') and not args.sonic:
            continue
        path = ROOT/item['path']
        if path.exists() and digest(path) == item['sha256']:
            print('Verified', item['path'], flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix+'.part')
        try:
            with urllib.request.urlopen(item['url'], timeout=120) as response, temporary.open('wb') as output:
                while chunk := response.read(1024**2):
                    output.write(chunk)
            if digest(temporary) != item['sha256']:
                raise ValueError('SHA-256 mismatch: '+item['path'])
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        print('Downloaded', item['path'], flush=True)


if __name__ == '__main__':
    main()

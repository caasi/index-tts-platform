"""Check or explicitly fetch upstream auxiliary assets excluded from source releases."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = 'https://raw.githubusercontent.com/index-tts/index-tts/'
REVISION = 'a371df7d0746a0ae7fdf075798b6b04e34a0132e'


def destination(root, item):
    source, relative = PurePosixPath(item['source']), PurePosixPath(item['path'])
    if (source.is_absolute() or len(source.parts) != 1 or relative.is_absolute()
            or '..' in source.parts or '..' in relative.parts):
        raise ValueError('Asset path must stay inside its source snapshot')
    base = (Path(root) / 'sources' / str(source)).resolve()
    target = base / str(relative)
    if base not in target.resolve().parents:
        raise ValueError('Asset destination escapes its source snapshot')
    return target


def install(root, item, data):
    target = destination(root, item)
    if len(data) != item['bytes'] or hashlib.sha256(data).hexdigest() != item['sha256']:
        raise ValueError('Asset length or SHA256 does not match the recorded upstream file')
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.tmp')
    try:
        temporary.write_bytes(data)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'fetch', 'copy'])
    parser.add_argument('--source', choices=['index-tts-vllm', 'index-tts-2.5-native'])
    parser.add_argument('--from-tree', type=Path, help='Downloaded upstream checkout, for copy')
    args = parser.parse_args()
    items = json.loads((ROOT / 'provenance/external-assets.json').read_text())
    if args.source:
        items = [item for item in items if item['source'] == args.source]
    failed = False
    cache = {}
    for item in items:
        target = destination(ROOT, item)
        valid = (target.is_file() and target.stat().st_size == item['bytes']
                 and hashlib.sha256(target.read_bytes()).hexdigest() == item['sha256'])
        if not valid and args.action != 'check':
            if args.action == 'copy':
                if args.from_tree is None:
                    parser.error('copy requires --from-tree')
                data = (args.from_tree / item['path']).read_bytes()
            else:
                url = UPSTREAM + REVISION + '/' + item['path']
                if url not in cache:
                    with urllib.request.urlopen(url, timeout=60) as response:
                        cache[url] = response.read(item['bytes'] + 1)
                data = cache[url]
            install(ROOT, item, data)
            valid = True
        print(json.dumps({'path': 'sources/' + item['source'] + '/' + item['path'],
                          'verified': valid}))
        failed |= not valid
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

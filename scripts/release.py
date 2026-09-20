"""Audit, build and verify a deterministic source-only archive (standard library)."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIRS = {'__pycache__', '.pytest_cache', '.ruff_cache', '.mypy_cache'}
PRIVATE_ROOTS = {'models', 'envs', 'runtime', 'logs', 'state', 'results', 'dist', 'toolchains'}
TEXT_SUFFIXES = {'.py', '.md', '.txt', '.json', '.jsonl', '.yaml', '.yml', '.toml', '.sh',
                 '.cpp', '.cu', '.h', '.hpp', '.cuh', '.in', '.vocab', '.typed', '.cfg', '.ini',
                 '.html', '.css', '.js', '.j2', '.patch', '.sha256', '.example'}
TEXT_NAMES = {'LICENSE', 'NOTICE', 'DISCLAIMER', 'INDEX_MODEL_LICENSE', 'MANIFEST.in',
              '.gitignore', '.dockerignore', 'Dockerfile', 'SHA256SUMS'}
PATTERNS = {
    'private_ipv4': re.compile(r'(?<![\w.])(?:10\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3})\.\d{1,3}(?![\w.])'),
    'shared_address_space': re.compile(r'(?<![\w.])100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}(?![\w.])'),
    'private_key': re.compile(r'-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----'),
    'access_token': re.compile(r'\b(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{25,})\b'),
    'url_credentials': re.compile(r'https?://[^\s/@:]+:[^\s/@]+@'),
    'home_directory': re.compile(r'(?<![\w])/(?:home|Users)/(?!runner(?:/|\b))[^\s/\"\'<>`]+/'),
    'deployment_directory': re.compile(r'(?<![\w])/(?:data/cfs|mnt/private)/'),
}


def normalized(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold()
                   if unicodedata.category(c) != 'Cf')


def files(root):
    """Ignore generated Python caches; do not follow any filesystem link."""
    root = Path(root)
    for directory, dirs, names in os.walk(root, followlinks=False):
        dirs.sort()
        names.sort()
        for name in list(dirs):
            p = Path(directory) / name
            if p.is_symlink() or name == '.git':
                yield p
                dirs.remove(name)
            elif name in CACHE_DIRS:
                dirs.remove(name)
        for name in names:
            if name.endswith(('.pyc', '.pyo')):
                continue
            yield Path(directory) / name


def snapshot(root):
    """Read each file once; the resulting bytes are both audited and archived."""
    root = Path(root)
    captured = {}
    for p in files(root):
        name = p.relative_to(root).as_posix()
        if p.is_symlink():
            captured[name] = {'kind': 'symbolic_link'}
        elif p.name == '.git':
            captured[name] = {'kind': 'repository_history'}
        else:
            try:
                fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, 'rb') as stream:
                    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                        captured[name] = {'kind': 'non_regular_file'}
                    else:
                        captured[name] = {'kind': 'file', 'data': stream.read()}
            except OSError:
                captured[name] = {'kind': 'unreadable_or_changed_file'}
    return captured


def audit(root, deny_terms=(), *, captured=None):
    if captured is None:
        captured = snapshot(root)
    terms = [normalized(t.strip()) for t in deny_terms if t.strip()]
    findings = []
    count = 0
    for name, entry in captured.items():
        rel = PurePosixPath(name)
        p = rel
        count += 1
        def add(rule, line=None):
            entry = {'path': rel.as_posix(), 'rule': rule}
            if line is not None:
                entry['line'] = line
            findings.append(entry)
        if entry['kind'] != 'file':
            add(entry['kind'])
            continue
        if (rel.parts[0] in PRIVATE_ROOTS or p.name in {'.env', 'credentials.json', 'secrets.json', 'secrets.yaml'}
                or p.name.endswith(('.local.json', '.local.yaml', '.pem', '.key'))
                or p.name.startswith('.env.') and p.name != '.env.example'):
            add('private_or_runtime_file')
        normalized_name = normalized(rel.as_posix())
        if any(t in normalized_name for t in terms):
            add('denied_identifier_in_path')
        if p.suffix not in TEXT_SUFFIXES and p.name not in TEXT_NAMES:
            add('non_source_file')
            continue
        try:
            content = entry['data'].decode('utf-8')
        except UnicodeError:
            add('binary_content')
            continue
        if '\0' in content:
            add('binary_content')
        for n, line in enumerate(content.splitlines(), 1):
            for name, pattern in PATTERNS.items():
                if pattern.search(line):
                    add(name, n)
            normalized_line = normalized(line) if terms else ''
            if terms and any(t in normalized_line for t in terms):
                add('denied_identifier', n)
    return {'ok': not findings, 'files_scanned': count, 'findings': findings,
            'scope': 'Selected source files; pattern scan is not proof of absence of every secret.'}


def build(root, output, deny_terms=()):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or root in output.parents:
        raise ValueError('Archive must be written outside the source directory')
    captured = snapshot(root)
    report = audit(root, deny_terms, captured=captured)
    if not report['ok']:
        raise ValueError('Source audit failed: ' + json.dumps(report['findings']))
    contents = {name: entry['data'] for name, entry in captured.items()}
    if 'SHA256SUMS' in contents:
        raise ValueError('SHA256SUMS is reserved for the archive manifest')
    contents['SHA256SUMS'] = ''.join(
        f'{hashlib.sha256(data).hexdigest()}  {name}\n'
        for name, data in sorted(contents.items())
    ).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    try:
        with temporary.open('wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode='w', format=tarfile.PAX_FORMAT) as archive:
                for name, data in sorted(contents.items()):
                    info = tarfile.TarInfo('index-tts-platform/' + name)
                    info.size = len(data)
                    info.mode = 0o755 if name.endswith('.sh') else 0o644
                    archive.addfile(info, io.BytesIO(data))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + '.sha256').write_text(f'{digest}  {output.name}\n')
    return {'archive': output.name, 'sha256': digest, 'files': len(contents), 'audit': report}


def verify(archive_path):
    with tarfile.open(archive_path, 'r:gz') as archive:
        content = {}
        for member in archive.getmembers():
            p = PurePosixPath(member.name)
            if (not member.isfile() or p.is_absolute() or '..' in p.parts
                    or not p.parts or p.parts[0] != 'index-tts-platform'
                    or member.name in content):
                raise ValueError('Unsafe or duplicate archive member')
            content[member.name] = archive.extractfile(member).read()
    manifest = content.pop('index-tts-platform/SHA256SUMS').decode()
    expected = {}
    for line in manifest.splitlines():
        digest, name = line.split('  ', 1)
        key = 'index-tts-platform/' + name
        if key in expected:
            raise ValueError('Duplicate manifest entry')
        expected[key] = digest
    actual = {name: hashlib.sha256(data).hexdigest() for name, data in content.items()}
    if actual != expected:
        raise ValueError('Archive file hashes do not match manifest')
    return {'ok': True, 'files_verified': len(actual)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['audit', 'build', 'verify'])
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--denylist', type=Path, help='Private, external UTF-8 file; one literal identifier per line')
    args = parser.parse_args()
    terms = args.denylist.read_text().splitlines() if args.denylist else []
    if args.denylist and (args.denylist.resolve() == args.root.resolve() or args.root.resolve() in args.denylist.resolve().parents):
        parser.error('Keep the private denylist outside the source directory')
    if args.action == 'audit':
        report = audit(args.root, terms)
    elif args.action == 'build':
        if args.output is None:
            parser.error('--output is required')
        report = build(args.root, args.output, terms)
    else:
        if args.output is None:
            parser.error('--output must name the archive to verify')
        report = verify(args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report.get('ok', report.get('audit', {}).get('ok', True)):
        raise SystemExit(1)


if __name__ == '__main__':
    main()

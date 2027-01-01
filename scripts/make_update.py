#!/usr/bin/env python3
"""Makes the small updates of the game out of the packages of a release.

    make_update.py TAG PACKAGES OUT [--before update.txt] [--notes notes.txt] [--gone gone.txt]

PACKAGES is the folder with the zip files of the release (DigRemaster-linux.zip, DigRemaster-windows.zip and, if they changed,
DigRemaster-data-1.zip ...; whole packages work as well). OUT gets the files that have to be added to the release: update.txt,
which the game reads, and every file that differs from the version before. Files that stayed the same are fetched from where
they were published first, so any older version finds everything it needs. gone.txt names files of older versions that nothing
reads any more, one in each line (data/name.dat): from 2.15 on the game takes them away."""
import argparse, gzip, hashlib, os, re, shutil, sys, zipfile

PROJECT = 'https://github.com/slipciok85/dig-remaster/releases/download/'
PROGRAM = {'linux': 'DigRemaster', 'windows': 'DigRemaster.exe'}


def old_list(path):
    known = {}
    if path and os.path.exists(path):
        for line in open(path, encoding='utf8'):
            w = line.split()
            if w[:1] == ['file'] and len(w) == 7:
                known[w[1], w[2]] = w[3:]
    return known


def notes(path):
    """The first paragraph is shown in the game. A line that begins with PL: is for those who play in Polish."""
    text = {'en': '', 'pl': ''}
    if path and os.path.exists(path):
        for line in open(path, encoding='utf8'):
            line = re.sub(r'[*_`#>]|\[|\]\([^)]*\)', '', line).strip()
            if line.upper().startswith('PL:'):
                text['pl'] = text['pl'] or line[3:].strip()
            elif line and not text['en']:
                text['en'] = line
    return {k: v.encode('utf8')[:560].decode('utf8', 'ignore') for k, v in text.items()}


def main():
    a = argparse.ArgumentParser()
    a.add_argument('tag'), a.add_argument('packages'), a.add_argument('out')
    a.add_argument('--before'), a.add_argument('--notes'), a.add_argument('--gone')
    a = a.parse_args()
    version = a.tag.lstrip('v')
    if not re.fullmatch(r'\d+(\.\d+){1,3}', version):
        sys.exit('The tag has to be a number like v2.15, not ' + a.tag)
    os.makedirs(a.out, exist_ok=True)
    before, now = old_list(a.before), {}
    # the packages of the programs are unpacked last, what they hold takes the place of the same file of the others
    zips = sorted((f for f in os.listdir(a.packages) if f.endswith('.zip')), key=lambda f: ('data' not in f, f))
    for name in zips:
        with zipfile.ZipFile(os.path.join(a.packages, name)) as z:
            for i in z.infolist():
                path = re.sub(r'^DigRemaster[A-Za-z0-9._ -]*/', '', i.filename)  # the one folder around it all, whatever it is called
                if i.is_dir():
                    continue
                for platform, program in PROGRAM.items():
                    if path == program or (path == 'README.txt' and platform in name.lower()):
                        key = platform, path
                        break
                else:
                    if not re.fullmatch(r'data/[A-Za-z0-9_-][A-Za-z0-9._-]*', path):
                        continue
                    key = 'all', path
                h, size = hashlib.sha256(), 0
                with z.open(i) as f:
                    while part := f.read(1 << 20):
                        h.update(part)
                        size += len(part)
                if key in now and now[key][1] != h.hexdigest() and 'data' not in now[key][2]:
                    sys.exit(f'{path} differs between the packages')
                now[key] = [str(size), h.hexdigest(), name, i.filename]
    for platform, program in PROGRAM.items():
        if (platform, program) not in now:
            sys.exit(f'{program} is missing: the release needs DigRemaster-{platform}.zip')
    lines, added = [], []
    for key, (size, sums, name, member) in now.items():
        was = before.get(key)
        if was and was[:2] == [size, sums]:
            lines.append((key, was))
        elif not before and key[0] == 'all':
            lines.append((key, [size, sums, size, '-']))  # the first version that can update itself: this is in every package
        else:
            packed = key[1] == PROGRAM.get(key[0])
            asset = f'update-{key[0]}.gz' if packed else 'update-' + ('' if key[0] == 'all' else key[0] + '-') + key[1].split('/')[-1]
            target = os.path.join(a.out, asset)
            with zipfile.ZipFile(os.path.join(a.packages, name)) as z, z.open(member) as f, \
                    (gzip.GzipFile(target, 'wb', 9, mtime=0) if packed else open(target, 'wb')) as o:
                shutil.copyfileobj(f, o, 1 << 20)
            lines.append((key, [size, sums, str(os.path.getsize(target)), PROJECT + a.tag + '/' + asset]))
            added.append(asset)
    gone = [x for x in open(a.gone, encoding='utf8').read().split() if re.fullmatch(r'data/[A-Za-z0-9_-][A-Za-z0-9._-]*', x)] if a.gone and os.path.exists(a.gone) else []
    gone = [x for x in gone if ('all', x) not in now]
    lines += [(k, v) for k, v in before.items() if k not in now and k[1] not in gone]  # packages with data that did not change need not be there
    text = notes(a.notes)
    with open(os.path.join(a.out, 'update.txt'), 'w', encoding='utf8', newline='\n') as f:
        f.write(f'DIGUPDATE 1\nversion {version}\n')
        for k in ('en', 'pl'):
            if text[k]:
                f.write(f'{k} {text[k]}\n')
        for (platform, path), v in sorted(lines):
            f.write(' '.join(['file', platform, path] + v) + '\n')
        for path in gone:
            f.write('gone ' + path + '\n')
    print(f'{version}: {len(lines)} files, new here: {", ".join(added) or "none"}')


if __name__ == '__main__':
    main()

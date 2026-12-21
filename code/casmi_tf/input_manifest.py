"""STRATEGY.md step 7: hash manifest of every input a final submission notebook attaches, plus its environment.

Run inside a copy of the final's Kaggle notebook (same inputs, accelerator None):
  python input_manifest.py /kaggle/input /kaggle/working/<name>_manifest.csv
Writes one row per file (top-level input, relative path, bytes, sha256) and <name>_env.txt (python, platform, pip freeze).
"""
import csv
import hashlib
import os
import platform
import subprocess
import sys
import time


def sha256(path, buf=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


def walk(root):
    for d, _, fs in os.walk(root, followlinks=True):
        for f in sorted(fs):
            p = os.path.join(d, f)
            rel = os.path.relpath(p, root).replace(os.sep, '/')
            parts = rel.split('/')
            # new Kaggle layout: datasets|notebooks|models/<owner>/<slug>/...; old layout: <slug>/...
            yield '/'.join(parts[:3] if parts[0] in ('datasets', 'notebooks', 'models') else parts[:1]), rel, p


def main():
    root, out = sys.argv[1], sys.argv[2]
    t0, n, tot = time.time(), 0, 0
    with open(out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['input', 'path', 'bytes', 'sha256'])
        for top, rel, p in sorted(walk(root), key=lambda x: x[1]):
            b = os.path.getsize(p)
            w.writerow([top, rel, b, sha256(p)])
            n, tot = n + 1, tot + b
            if n % 500 == 0:
                print(f'{n} files, {tot / 1e9:.1f} GB ({time.time() - t0:.0f}s)', flush=True)
    env = out.replace('_manifest.csv', '_env.txt')
    freeze = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout
    with open(env, 'w') as fh:
        fh.write(f'python {sys.version}\nplatform {platform.platform()}\n'
                 f'KAGGLE_DOCKER_IMAGE {os.environ.get("KAGGLE_DOCKER_IMAGE", "?")}\n'
                 f'KAGGLE_CONTAINER_NAME {os.environ.get("KAGGLE_CONTAINER_NAME", "?")}\n\n' + freeze)
    print(f'manifest {out}: {n} files, {tot / 1e9:.2f} GB, {time.time() - t0:.0f}s; env {env}', flush=True)
    # per-input summary for the log
    agg = {}
    for r in csv.DictReader(open(out)):
        a = agg.setdefault(r['input'], [0, 0])
        a[0] += 1; a[1] += int(r['bytes'])
    for k, (c, b) in sorted(agg.items()):
        print(f'INPUT {k}: {c} files, {b / 1e6:.1f} MB', flush=True)
    print('ENV BEGIN\n' + open(env).read() + '\nENV END', flush=True)
    print('MANIFEST CSV BEGIN', flush=True)  # outputs of private runs cannot be downloaded here; the log carries the data
    print(open(out).read(), flush=True)
    print('MANIFEST CSV END', flush=True)


if __name__ == '__main__':
    import tempfile
    with tempfile.TemporaryDirectory() as t:  # self-check: sha256 of a known file
        os.makedirs(os.path.join(t, 'ds'))
        open(os.path.join(t, 'ds', 'a.txt'), 'wb').write(b'abc')
        assert list(walk(t)) == [('ds', 'ds/a.txt', os.path.join(t, 'ds', 'a.txt'))]
        os.makedirs(os.path.join(t, 'datasets', 'own', 'slug', 'sub'))
        open(os.path.join(t, 'datasets', 'own', 'slug', 'sub', 'b'), 'wb').write(b'')
        assert [x[0] for x in walk(t)] in (['ds', 'datasets/own/slug'], ['datasets/own/slug', 'ds']), list(walk(t))
        assert sha256(os.path.join(t, 'ds', 'a.txt')) == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
    main()

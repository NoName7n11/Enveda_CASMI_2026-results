import glob, re, sys, collections
import pyarrow.parquet as pq
tr = set(pq.read_table('../dataset/train.parquet', columns=['inchikey14']).column(0).to_pylist())
pat = re.compile(rb'(?:INCHIAUX=(?:InChIKey=)?|InChIKey: |INCHIKEY=)([A-Z]{14})-')
files = {'gnps': glob.glob('runs/extsrc/gnps/*.mgf'), 'massbank': glob.glob('runs/extsrc/massbank/*.msp')}
for f in sorted(glob.glob('runs/extsrc/msnlib/*.mgf')):
    files['msnlib_' + f.split('_')[-3] if '2025' in f else 'msnlib_2024'] = files.get('msnlib_2024', []) + [f] if '2024' in f else [f]
allk = collections.Counter(); new = set(); n_spec_new = 0
for name, fs in files.items():
    ks = collections.Counter()
    for f in fs:
        with open(f, 'rb') as h:
            for line in h:
                m = pat.match(line)
                if m: ks[m.group(1).decode()] += 1
    nk = {k for k in ks if k not in tr}; new |= nk
    sn = sum(ks[k] for k in nk); n_spec_new += sn
    print(f'{name}: spectra {sum(ks.values()):,} structs {len(ks):,} | not in train: structs {len(nk):,} ({len(nk)/max(1,len(ks)):.1%}) spectra {sn:,}', flush=True)
print(f'TOTAL new structures {len(new):,}, spectra {n_spec_new:,} (train structs {len(tr):,})')

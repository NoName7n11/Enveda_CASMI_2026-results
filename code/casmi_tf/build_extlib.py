"""Rebuild the external spectral libraries used by the 0.487 extlib overlay from their public sources (AUDIT.md: yellow
"no build code" -> green). Formats match what the overlay reads:

  Source A  <out>/extlib/ext_meta.parquet (inchikey14, normalized_smiles, adduct, ionization_mode, instrument_type,
            precursor_mz, formula) + ext_mz.npy / ext_in.npy (N x 128 float32: the 128 most intense peaks, sorted by m/z,
            zero-padded; sqrt intensities, L2-normalised)  <- MGF files (MSnLib Zenodo 21105617, GNPS public libraries)
  Source B  <out>/massbank/spectra.parquet (smiles, exact_mass, ion_mode, mzs, intensities, is_casmi_subset, ...)
            <- MassBank-data release MSP (MassBank_NISTformat.msp: MassBank records in NIST *file format*)

Source A: MS2 spectra with a structure. Source B: every MassBank record with a structure (all spectrum types, as
the shipped harmonized file; the overlay uses them all). GNPS entries whose library name contains NIST are dropped (competition rule: NIST
data not allowed). is_casmi_subset marks MassBank CASMI-challenge records (accession contains "CASMI").

  python -m casmi_tf.build_extlib --mgf runs/extsrc/msnlib/*.mgf [runs/extsrc/gnps/x.mgf] \
      --msp runs/extsrc/massbank/MassBank_NISTformat.msp --out runs/extlib_ours
"""
import argparse
import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd

TOPK = 128


def _peaks(lines):
    mz, it = [], []
    for ln in lines:
        p = ln.replace('\t', ' ').split()
        if len(p) >= 2:
            try:
                mz.append(float(p[0])); it.append(float(p[1]))
            except ValueError:
                pass
    return np.asarray(mz, np.float64), np.asarray(it, np.float64)


def read_mgf(path):
    hdr, pk = None, []
    with open(path, encoding='utf-8', errors='replace') as f:
        for ln in f:
            ln = ln.strip()
            if ln == 'BEGIN IONS':
                hdr, pk = {}, []
            elif ln == 'END IONS':
                if hdr is not None:
                    yield hdr, _peaks(pk)
                hdr = None
            elif hdr is not None:
                if '=' in ln and not ln[:1].isdigit():
                    k, v = ln.split('=', 1); hdr[k.strip().upper()] = v.strip()
                elif ln:
                    pk.append(ln)


def read_msp(path):
    hdr, pk, in_pk = {}, [], False
    with open(path, encoding='utf-8', errors='replace') as f:
        for ln in f:
            ln = ln.rstrip('\n')
            if not ln.strip():
                if hdr:
                    yield hdr, _peaks(pk)
                hdr, pk, in_pk = {}, [], False
            elif in_pk:
                pk.append(ln)
            elif ':' in ln:
                k, v = ln.split(':', 1); k = k.strip().lower()
                hdr.setdefault(k, v.strip())
                in_pk = k == 'num peaks'
    if hdr:
        yield hdr, _peaks(pk)


def top_peaks(mz, it):
    ok = (mz > 0) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
    mz, it = mz[ok], it[ok]
    if len(mz) > TOPK:
        keep = np.argsort(-it, kind='stable')[:TOPK]; mz, it = mz[keep], it[keep]
    o = np.argsort(mz, kind='stable')
    mz, it = mz[o], it[o]
    it = np.sqrt(it)   # as the shipped extlib (checked on MSnLib spectra: shipped relative = sqrt(raw relative))
    return mz, it / (np.linalg.norm(it) + 1e-12)


def _key_smiles(smi, inchikey, Chem):
    """(inchikey14, canonical smiles) from the record; key from the record's InChIKey when present."""
    m = Chem.MolFromSmiles(smi) if smi and smi.upper() not in ('N/A', 'NA', 'NAN') else None
    if m is None:
        return None, None
    k = inchikey.split('-')[0] if inchikey and len(inchikey) >= 14 and inchikey[:14].isalpha() else Chem.MolToInchiKey(m)[:14]
    return (k or None), Chem.MolToSmiles(m)


def build_a(mgfs, Chem):
    meta, mzs, its, drop = [], [], [], dict(not_ms2=0, no_struct=0, nist=0, few_peaks=0, no_prec=0)
    for path in mgfs:
        n0 = len(meta)
        for h, (mz, it) in read_mgf(path):
            lib = (h.get('ORGANISM', '') + ' ' + h.get('LIBRARYNAME', '')).upper()
            if 'NIST' in lib:
                drop['nist'] += 1; continue
            if h.get('MSLEVEL', '2') not in ('2', '2.0'):
                drop['not_ms2'] += 1; continue
            try:
                prec = float(h.get('PEPMASS', h.get('PRECURSOR_MZ', '0')).split()[0])
            except ValueError:
                prec = 0.0
            if prec <= 0:
                drop['no_prec'] += 1; continue
            key, smi = _key_smiles(h.get('SMILES', ''), h.get('INCHIKEY', h.get('INCHIAUX', '')), Chem)
            if key is None:
                drop['no_struct'] += 1; continue
            mz, it = top_peaks(mz, it)
            if len(mz) < 3:
                drop['few_peaks'] += 1; continue
            mode = h.get('IONMODE', '').lower()
            meta.append(dict(inchikey14=key, normalized_smiles=smi, adduct=h.get('ADDUCT', ''),
                             ionization_mode='negative' if mode.startswith('neg') else 'positive',
                             instrument_type=h.get('INSTRUMENT_TYPE', h.get('SOURCE_INSTRUMENT', '')),
                             precursor_mz=prec, formula=h.get('FORMULA', ''), source=os.path.basename(path)))
            mzs.append(mz); its.append(it)
        print(f'  {os.path.basename(path)}: {len(meta) - n0:,} spectra', flush=True)
    M = np.zeros((len(meta), TOPK), np.float32); I = np.zeros_like(M)
    for i, (a, b) in enumerate(zip(mzs, its)):
        M[i, :len(a)] = a; I[i, :len(b)] = b
    return pd.DataFrame(meta), M, I, drop


def build_b(msp, Chem):
    rows, drop = [], dict(no_struct=0, few_peaks=0, no_mass=0)
    for h, (mz, it) in read_msp(msp):
        key, smi = _key_smiles(h.get('smiles', ''), h.get('inchikey', ''), Chem)
        if key is None:
            drop['no_struct'] += 1; continue
        em = _num(h.get('exactmass'))
        if not em > 0:
            drop['no_mass'] += 1; continue
        ok = (mz > 0) & (it > 0)
        if ok.sum() < 3:
            drop['few_peaks'] += 1; continue
        acc = h.get('db#', '')
        rows.append(dict(spectrum_id=acc, source='MassBank', name=h.get('name', ''), smiles=smi, inchikey=h.get('inchikey', ''),
                         formula=h.get('formula', ''), exact_mass=em, precursor_mz=_num(h.get('precursormz')),
                         adduct=h.get('precursor_type', ''), ms_type=h.get('spectrum_type', ''), ion_mode=h.get('ion_mode', '').lower(),
                         instrument_type=h.get('instrument_type', ''), mzs=mz[ok], intensities=it[ok],
                         is_casmi_subset='CASMI' in acc.upper()))
    return pd.DataFrame(rows), drop


def _num(v):
    try:
        return float(v.split()[0])
    except (AttributeError, ValueError, IndexError):
        return float('nan')


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mgf', nargs='*', default=[])
    ap.add_argument('--msp', default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    mgfs = sorted(p for g in a.mgf for p in glob.glob(g))
    prov = dict(inputs={os.path.basename(p): sha(p) for p in mgfs + ([a.msp] if a.msp else [])})
    if mgfs:
        meta, M, I, drop = build_a(mgfs, Chem)
        d = os.path.join(a.out, 'extlib'); os.makedirs(d, exist_ok=True)
        meta.drop(columns='source').to_parquet(os.path.join(d, 'ext_meta.parquet'), index=False)
        np.save(os.path.join(d, 'ext_mz.npy'), M); np.save(os.path.join(d, 'ext_in.npy'), I)
        prov['source_a'] = dict(spectra=len(meta), keys=int(meta.inchikey14.nunique()), dropped=drop,
                                per_file=meta.source.value_counts().to_dict())
        print('Source A', prov['source_a']['spectra'], 'spectra', prov['source_a']['keys'], 'keys', drop, flush=True)
    if a.msp:
        mb, drop = build_b(a.msp, Chem)
        d = os.path.join(a.out, 'massbank'); os.makedirs(d, exist_ok=True)
        mb.to_parquet(os.path.join(d, 'spectra.parquet'), index=False)
        prov['source_b'] = dict(spectra=len(mb), casmi_subset=int(mb.is_casmi_subset.sum()), dropped=drop)
        print('Source B', prov['source_b'], flush=True)
    json.dump(prov, open(os.path.join(a.out, 'PROVENANCE.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

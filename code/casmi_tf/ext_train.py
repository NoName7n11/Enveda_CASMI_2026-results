"""Open-library spectra (MSnLib / GNPS MGF, MassBank MSP) -> rows in the competition train.parquet schema, for training
fingerprint models on train + external data (plan docs/superpowers/plans/2026-11-21-ext-data-fingerprint-models.md).

Keeps only structures NOT in train (InChIKey-14 from RDKit, never from the record) and never a replica-panel structure
(the replica gate must stay unseen). Drops NIST records (competition rule), non-MS2, unknown adducts, < 3 peaks.
Intensities max-normalised as train; NCE -> eV as train does it: round(NCE * precursor_mz / 500, 1).

  python -m casmi_tf.ext_train --code <v4b code dir> --mgf runs/extsrc/msnlib/*.mgf runs/extsrc/gnps/*.mgf \
      --msp runs/extsrc/massbank/MassBank_NISTformat.msp --train_structs runs/v2pool/train_structs.parquet \
      --replica runs/replica/answers.csv --out runs/ext/ext_train.parquet
"""
import argparse
import hashlib
import os
import re
import sys

import numpy as np
import pandas as pd

from casmi_tf.build_extlib import read_mgf, read_msp


def _ce(raw, prec, nce):
    """(collision_energy_ev list | None, units) from a header string; NCE converted as train."""
    nums = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', raw or '')]
    if not nums:
        return None, 'unknown'
    if nce or re.search(r'NCE|%|nominal', raw, re.I):
        return [round(x * prec / 500, 1) for x in nums], 'NCE'
    return nums, 'eV'


def _row(smi, adduct, mode, prec, mz, it, lib, instr, ce, units, Chem, chem, unk):
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None or prec <= 0 or chem.adduct_index(adduct) == unk:
        return None
    ok = (mz > 0) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
    if ok.sum() < 3:
        return None
    o = np.argsort(mz[ok], kind='stable'); mz, it = mz[ok][o], it[ok][o]
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    return dict(inchikey14=Chem.MolToInchiKey(m)[:14], normalized_smiles=Chem.MolToSmiles(m), molecular_formula=CalcMolFormula(m),
                ingest_lib=lib, instrument_type=instr, adduct=adduct, ionization_mode=mode, precursor_mz=float(prec),
                precursor_error_ppm=np.nan, collision_energy_ev=ce, collision_energy_orig_units=units,
                base_peak_intensity=np.nan, num_peaks=len(mz), ms2_mzs=mz.tolist(), ms2_normalized_intensities=(it / it.max()).tolist())


_ALIAS = {'M+FA-H': 'M+CH2O2-H', 'M+FA': 'M+CH2O2-H', 'M+formate': 'M+CH2O2-H', 'M+H-H2O': 'M-H2O+H', 'M+H-2H2O': 'M-2H2O+H'}


def gnps_adduct(h):
    """GNPS MGF has no ADDUCT field: the adduct is NAME's last token ('M+H', '[M+H]', '[M+H]+'); '' if none."""
    if h.get('ADDUCT'):
        return h['ADDUCT']
    tok = (h.get('NAME', '').split() or [''])[-1]
    core = tok[1:].split(']')[0] if tok.startswith('[') else tok
    if not re.fullmatch(r'\d?M[+-][A-Za-z0-9+-]+|\d?M', core):
        return ''
    core = _ALIAS.get(core, core)
    return f"[{core}]{'-' if _mode(h.get('IONMODE', ''), '') == 'negative' else '+'}"


def _mode(s, adduct):
    s = (s or '').strip().lower()
    return 'negative' if s.startswith('n') or (not s and adduct.endswith('-')) else 'positive'


def build_ext(mgfs, msp, train_keys, replica_keys):
    from rdkit import Chem, RDLogger
    from casmi import chem
    RDLogger.DisableLog('rdApp.*')
    unk = chem.adduct_index('<unk>')
    rows, drop = [], dict(nist=0, not_ms2=0, bad=0)
    for path in mgfs:
        msn = 'msnlib' in path.replace('\\', '/').lower()
        for h, (mz, it) in read_mgf(path):
            if 'NIST' in (h.get('ORGANISM', '') + ' ' + h.get('LIBRARYNAME', '')).upper():
                drop['nist'] += 1; continue
            if h.get('MSLEVEL', '2') not in ('2', '2.0'):
                drop['not_ms2'] += 1; continue
            try:
                prec = float(h.get('PEPMASS', h.get('PRECURSOR_MZ', '0')).split()[0])
            except (ValueError, IndexError):
                prec = 0.0
            ad = h.get('ADDUCT', '') if msn else gnps_adduct(h)
            ce, units = _ce(h.get('COLLISION_ENERGY', ''), prec, True) if msn else (None, 'unknown')
            r = _row(h.get('SMILES', ''), ad, _mode(h.get('IONMODE', ''), ad), prec, mz, it, 'pluskal_ms2' if msn else 'gnps',
                     'Orbitrap' if msn else h.get('SOURCE_INSTRUMENT', h.get('INSTRUMENT_TYPE', '')), ce, units, Chem, chem, unk)
            if r is None:
                drop['bad'] += 1
            else:
                rows.append(r)
    for h, (mz, it) in (read_msp(msp) if msp else []):
        if 'NIST' in h.get('comments', '').upper() or h.get('spectrum_type', 'MS2').upper() != 'MS2':
            drop['not_ms2'] += 1; continue
        try:
            prec = float(h.get('precursormz', '0').split()[0])
        except (ValueError, IndexError):
            prec = 0.0
        ad = h.get('precursor_type', '')
        ce, units = _ce(h.get('collision_energy', ''), prec, False)
        r = _row(h.get('smiles', ''), ad, _mode(h.get('ion_mode', ''), ad), prec, mz, it, 'massbank', h.get('instrument_type', ''),
                 ce, units, Chem, chem, unk)
        if r is None:
            drop['bad'] += 1
        else:
            rows.append(r)
    d = pd.DataFrame(rows)
    n = len(d)
    d = d[~d.inchikey14.isin(train_keys | replica_keys)].reset_index(drop=True) if n else d
    print(f'ext: {len(d):,} spectra, {d.inchikey14.nunique() if n else 0:,} new structures; dropped {drop}, '
          f'in train / replica {n - len(d):,}', flush=True)
    return d


SPEC_COLS = ['inchikey14', 'ingest_lib', 'instrument_type', 'adduct', 'ionization_mode', 'precursor_mz', 'precursor_error_ppm',
             'collision_energy_ev', 'collision_energy_orig_units', 'base_peak_intensity', 'num_peaks', 'ms2_mzs',
             'ms2_normalized_intensities']   # the columns casmi.build.build_spec_cache reads


def concat_train(train_parquet, ext_parquet, out):
    """Competition train + external rows (SPEC_COLS only, train's types) streamed into one parquet for build_spec_cache."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(train_parquet)
    schema = pa.schema([pf.schema_arrow.field(c) for c in SPEC_COLS])
    with pq.ParquetWriter(out, schema) as w:
        for rg in range(pf.metadata.num_row_groups):
            w.write_table(pf.read_row_group(rg, columns=SPEC_COLS))
        w.write_table(pa.Table.from_pandas(pd.read_parquet(ext_parquet, columns=SPEC_COLS), schema=schema, preserve_index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', required=True); ap.add_argument('--mgf', nargs='*', default=[]); ap.add_argument('--msp')
    ap.add_argument('--train_structs', required=True); ap.add_argument('--replica', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    tk = set(pd.read_parquet(a.train_structs, columns=['inchikey14']).inchikey14)
    rk = set(pd.read_csv(a.replica).inchikey14)
    d = build_ext(a.mgf, a.msp, tk, rk)
    assert not (set(d.inchikey14) & (tk | rk))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    d.to_parquet(a.out, index=False)
    print(d.ingest_lib.value_counts().to_dict(), 'sha256', hashlib.sha256(open(a.out, 'rb').read()).hexdigest(), flush=True)


if __name__ == '__main__':
    main()

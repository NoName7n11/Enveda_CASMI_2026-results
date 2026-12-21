"""ROADMAP M1: MIST (Goldman et al.; coleygroup/MIST, MIT; checkpoint mist_msg_noaug.ckpt, Zenodo 23303289, host 757307)
as a spectrum -> fingerprint view for our candidates.

MIST reads subformula-annotated peaks, so it needs a candidate formula: one forward pass per (molecule, formula). Input
built the way MIST's own cache builder does (featurizers.merge_ms_spectrum + assign_subformulae + PeakFormula.featurize):
max-pool peaks at 4 decimals over all positive spectra, drop m/z > precursor + 1, sqrt(intensity / max), top 60 > 0.001,
assign subformulae (20 ppm), keep the 10 most intense + a CLS row for the precursor formula. Output = 4,096-bit Morgan r2
(no chirality) probabilities; candidates get the same fingerprint (`morgan4096`).

  sys.path: <MIST repo>/src   (import mist)
"""
import numpy as np

MAX_PEAKS = 10
ION_MAP = {"[M+H]+": "[M+H]+", "[M+Na]+": "[M+Na]+", "[M+K]+": "[M+K]+", "[M+NH4]+": "[M+H3N+H]+",
           "[M+H-H2O]+": "[M-H2O+H]+", "[M]+": "[M]+"}


def merge_peaks(spectra, parent_mz):
    """spectra: [(mz array, intensity array)] of one molecule's positive spectra -> (n, 2) MIST-merged peaks."""
    peaks = {}
    for mz, it in spectra:
        mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
        if not len(it) or it.max() <= 0:
            continue
        for m, i in zip(mz, it / it.max()):
            k = round(float(m), 4)
            if k not in peaks or i > peaks[k][1]:
                peaks[k] = [float(m), float(i)] if k not in peaks else [peaks[k][0], float(i)]
    a = np.asarray(list(peaks.values()), np.float64).reshape(-1, 2)
    a = a[(a[:, 0] <= parent_mz + 1) & (a[:, 1] > 0)]
    if not len(a):
        return a
    a[:, 1] = np.sqrt(a[:, 1] / a[:, 1].max())
    a = a[np.argsort(a[:, 1])[::-1][:60]]
    return a[a[:, 1] > 0.001]


def featurize(peaks, formula, ion, instrument="qtof"):
    """One MIST input row (padded to MAX_PEAKS + 1), or None if the ion is not a MIST ion."""
    from mist.data.featurizers import assign_subformulae
    from mist.utils import chem_utils as cu
    ion = ION_MAP.get(ion)
    if ion is None:
        return None
    tree = assign_subformulae({"cand_form": formula, "cand_ion": ion,
                               "output_tbl": {"mz": peaks[:, 0].tolist(), "ms2_inten": peaks[:, 1].tolist()} if len(peaks) else None})
    t = tree["output_tbl"]
    if t is None:
        frags, ints, ions = [], [], []
    else:
        o = np.argsort(np.asarray(t["ms2_inten"]))[::-1][:MAX_PEAKS]
        frags = [t["formula"][j] for j in o]; ints = [t["ms2_inten"][j] for j in o]; ions = [t["ions"][j] for j in o]
    n = len(frags) + 1
    row = dict(form_vec=np.zeros((MAX_PEAKS + 1, len(cu.VALID_ELEMENTS)), np.float32), ion_vec=np.zeros(MAX_PEAKS + 1, np.int64),
               intens=np.zeros(MAX_PEAKS + 1, np.float32), types=np.zeros(MAX_PEAKS + 1, np.int64))
    row["form_vec"][:n] = [cu.formula_to_dense(f) for f in frags] + [cu.formula_to_dense(formula)]
    row["ion_vec"][:n] = [cu.get_ion_idx(i) for i in ions] + [cu.get_ion_idx(ion)]
    row["intens"][:n] = ints + [1.0]
    row["types"][:n] = [0] * len(frags) + [3]
    row["num_peaks"] = n
    row["instruments"] = cu.instrument_to_idx.get(instrument, cu.instrument_to_idx["unknown"])
    return row


def load(ckpt, device="cpu"):
    import torch
    from mist.models.scaled_mist import ScaledMIST
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)  # downloaded file: never unpickle arbitrary objects
    m = ScaledMIST(**ck["config"]["model"])
    m.load_state_dict(ck["ema_model"], strict=True)
    return m.to(device).eval()


def predict(model, rows, device="cpu", bs=256):
    """rows from featurize -> (len(rows), 4096) float32 bit probabilities."""
    import torch
    out = []
    with torch.inference_mode():
        for s in range(0, len(rows), bs):
            r = rows[s:s + bs]
            b = {k: torch.as_tensor(np.stack([x[k] for x in r])).to(device) for k in ("form_vec", "ion_vec", "intens", "types")}
            b["num_peaks"] = torch.as_tensor([x["num_peaks"] for x in r], dtype=torch.long, device=device)
            b["instruments"] = torch.as_tensor([x["instruments"] for x in r], dtype=torch.long, device=device)
            out.append(model(b)[0].float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 4096), np.float32)


_GEN = None


def morgan4096(smiles):
    """MIST's target fingerprint (Morgan r2, 4096, no chirality) as a 0/1 float32 vector, or None."""
    global _GEN
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    _GEN = _GEN or rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    m = Chem.MolFromSmiles(smiles)
    return None if m is None else np.asarray(_GEN.GetFingerprintAsNumPy(m), np.float32)


def score(prob, fps):
    """Candidate scores: cosine between predicted probabilities and candidate bits (MIST retrieval uses cosine)."""
    fps = np.asarray(fps, np.float32)
    return fps @ prob / (np.linalg.norm(fps, axis=1) * np.linalg.norm(prob) + 1e-9)

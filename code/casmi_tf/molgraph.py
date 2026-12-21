"""Molecule -> graph-transformer inputs: per-heavy-atom feature ids + shortest-path-distance matrix."""
import numpy as np
from rdkit import Chem

MAX_ATOMS = 64
MAX_DIST = 8  # distances >= MAX_DIST share one bucket; 0 = self, MAX_DIST + 1 = padding
ELEMENTS = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "B", "Se"]  # 0 = other
# per-atom categorical features: (element, degree, total Hs, formal charge, aromatic, in ring)
FEATURE_SIZES = (len(ELEMENTS) + 1, 7, 5, 5, 2, 2)


def featurize(smiles, max_atoms=MAX_ATOMS):
    """-> (atom feature ids (max_atoms, 6) int8, SPD (max_atoms, max_atoms) int8, n_atoms) or None."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > max_atoms:
        return None
    n = mol.GetNumAtoms()
    feats = np.zeros((max_atoms, len(FEATURE_SIZES)), np.int8)
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        feats[a.GetIdx()] = (
            ELEMENTS.index(sym) + 1 if sym in ELEMENTS else 0,
            min(a.GetDegree(), 6),
            min(a.GetTotalNumHs(), 4),
            min(max(a.GetFormalCharge(), -2), 2) + 2,
            int(a.GetIsAromatic()),
            int(a.IsInRing()),
        )
    spd = np.full((max_atoms, max_atoms), MAX_DIST + 1, np.int8)
    d = Chem.GetDistanceMatrix(mol)
    spd[:n, :n] = np.minimum(d, MAX_DIST).astype(np.int8)  # disconnected pairs (1e8) clip to MAX_DIST
    return feats, spd, n

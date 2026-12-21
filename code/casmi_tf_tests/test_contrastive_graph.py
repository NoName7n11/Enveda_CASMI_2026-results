import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi_tf import molgraph, submit  # noqa: E402
from casmi_tf.train_contrastive import MolEncoder, mol_kwargs  # noqa: E402


def test_graph_branch_warm_start_identity_and_isomers():
    torch.manual_seed(0)
    old = MolEncoder(64, 16).eval()
    new = MolEncoder(64, 16, graph_d=32, graph_layers=2, graph_heads=4).eval()
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("graph.") for k in missing)

    smiles = ["CCO", "COC", "C" * (molgraph.MAX_ATOMS + 1)]  # ethanol / dimethyl ether isomers; one too big
    fp = torch.zeros(3, 64)  # identical fingerprints: only the graph can separate them
    el = torch.zeros(3, len(MolEncoder(64, 16).net[0].weight[0]) - 64)
    g = submit.mol_graphs(smiles)
    with torch.no_grad():
        assert torch.allclose(new(fp, el, g), old(fp, el))  # zero-init branch = old checkpoint exactly
        torch.nn.init.normal_(new.graph.out.weight)
        z = new(fp, el, g)
    assert torch.isfinite(z).all()  # molecule over MAX_ATOMS keeps the CLS token -> no NaN
    assert not torch.allclose(z[0], z[1])  # isomers now differ


def test_mol_kwargs_defaults_for_old_checkpoints():
    assert mol_kwargs({"n_bits": 4096}) == {"graph_d": 0, "graph_layers": 4, "graph_heads": 8}
    assert mol_kwargs({"graph_d": 256})["graph_d"] == 256

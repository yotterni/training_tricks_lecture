"""Retrieve a protein chain and (optionally) its sequence-indexed experimental Cα trace."""
from dataclasses import dataclass
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


@dataclass
class PDBChain:
    pdb_id: str
    chain_id: str  # author chain ID
    label_chain: str  # mmCIF label_asym_id
    sequence: str
    ca: np.ndarray  # shape (L,3); NaN where no Cα was resolved in model 1
    path: Path

    @property
    def label(self):
        return f'{self.pdb_id}:{self.chain_id}'


def pull_protein(pdb_id, chain_id=None, *, with_reference=False, cache_dir='assets/pdb'):
    """Return the canonical polymer sequence, or a PDBChain for separate evaluation.

    Use an author chain ID (case-sensitive). An unambiguous single protein chain
    may be selected by PDB ID alone. Sequence includes unresolved residues.
    """
    code = str(pdb_id).strip().upper()
    if not re.fullmatch(r'[0-9][A-Z0-9]{3}', code):
        raise ValueError('Expected a four-character PDB ID, e.g. 1UBQ.')
    root = Path(cache_dir); root.mkdir(parents=True, exist_ok=True)
    path = root / f'{code}.cif'
    if not path.exists():
        with NamedTemporaryFile(dir=root, suffix='.part', delete=False) as tmp:
            part = Path(tmp.name)
            try:
                with urlopen(f'https://files.rcsb.org/download/{code}.cif', timeout=60) as response:
                    shutil.copyfileobj(response, tmp)
                tmp.close(); part.replace(path)
            finally:
                part.unlink(missing_ok=True)
    d = MMCIF2Dict(str(path))
    if '_entity_poly.entity_id' not in d or '_pdbx_poly_seq_scheme.asym_id' not in d:
        raise ValueError(f'{code}: no polymer chains with sequence mapping.')
    seqs = {eid: ''.join(seq.split()).upper() for eid, kind, seq in zip(
        d['_entity_poly.entity_id'], d['_entity_poly.type'], d['_entity_poly.pdbx_seq_one_letter_code_can'])
        if kind.lower() == 'polypeptide(l)'}
    scheme = zip(d['_pdbx_poly_seq_scheme.pdb_strand_id'], d['_pdbx_poly_seq_scheme.asym_id'], d['_pdbx_poly_seq_scheme.entity_id'])
    chains = {auth:(label, eid) for auth,label,eid in scheme if eid in seqs}
    if chain_id is None and len(chains) == 1:
        chain_id = next(iter(chains))
    if chain_id not in chains:
        raise ValueError(f'{code}: specify one protein chain; available: {", ".join(chains) or "none"}')
    label, eid = chains[chain_id]; sequence = seqs[eid]
    if not with_reference: return sequence
    ca = np.full((len(sequence), 3), np.nan); best = np.full(len(sequence), -np.inf)
    atoms = zip(*(d['_atom_site.'+k] for k in ('label_asym_id','label_atom_id','pdbx_PDB_model_num','label_seq_id','type_symbol','occupancy','Cartn_x','Cartn_y','Cartn_z')))
    for asym, atom, model, pos, element, occupancy, x, y, z in atoms:
        if (asym, atom, model, element) != (label, 'CA', '1', 'C') or not pos.isdigit(): continue
        i = int(pos)-1; occ = float(occupancy)
        if 0 <= i < len(ca) and occ > best[i]:
            ca[i] = (float(x), float(y), float(z)); best[i] = occ
    if np.isfinite(ca[:,0]).sum() < 3: raise ValueError(f'{code}:{chain_id}: too few observed Cα atoms for RMSD')
    return PDBChain(code, chain_id, label, sequence, ca, path.resolve())

"""Small, pretrained ESMFold structure-module-only ablation for Lecture 6.

Uses the published 8M/270K head with the corresponding ESM2-t6 encoder, not
ESMFold v1's 3B encoder. Implements the single-sequence inference path from
facebookresearch/esm/esm/esmfold/v1/esmfold.py with the Transformers 4.48 trunk.
"""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.request import urlopen
import shutil

import torch
from torch import nn
from omegaconf import DictConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode
from transformers import EsmForMaskedLM
from transformers.models.esm.configuration_esm import TrunkConfig
from transformers.models.esm.modeling_esmfold import EsmFoldingTrunk
from transformers.models.esm.openfold_utils import residue_constants

from fold_helpers import evaluate_ca
LM_URL = 'https://huggingface.co/facebook/esm2_t6_8M_UR50D/resolve/c731040fcd8d73dceaa04b0a8e6329b345b0f5df/'
HEAD = 'esmfold_structure_module_only_8M_270K.pt'
HEAD_HASH = 'cda1295301e94684d130d29d8e88f533d44833e91420c999d4d6543adca1eaf9'


def _get(root, name, url, digest):
    p = root / name
    if not p.exists() or sha256(p.read_bytes()).hexdigest() != digest:
        tmp = p.with_suffix('.part')
        with urlopen(url, timeout=90) as response, tmp.open('wb') as out:
            shutil.copyfileobj(response, out)
        if sha256(tmp.read_bytes()).hexdigest() != digest:
            tmp.unlink(); raise ValueError(f'Checksum failed: {name}')
        tmp.replace(p)
    return p


def assets(root=Path('assets/colab8m')):
    """Download model weights only; target proteins are supplied by the caller."""
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    for name, digest in [('config.json','facb9355e8252149f6f99dff5fd1e32e890c3c655362b261d0c81cd6b5839c85'),
                         ('model.safetensors','24c5fa474c48f3b754b86efe752d5f189d2bcd88190fa2270fc92b2ef3034189'),
                         ('vocab.txt','0b82cc0a7c7cf9e567b1e5892d793285b9fbae822c964ca48696f7db44598e03')]:
        _get(root, name, LM_URL+name, digest)
    _get(root, HEAD, 'https://dl.fbaipublicfiles.com/fair-esm/models/'+HEAD, HEAD_HASH)
    return root, (root/'vocab.txt').read_text().splitlines()


def fresh_lm(root, device):
    return EsmForMaskedLM.from_pretrained(root, local_files_only=True).float().to(device)


class SmallStructureHead(nn.Module):
    def __init__(self, root):
        super().__init__()
        # Only load the hash-verified published head. Restrict its config types, too.
        with torch.serialization.safe_globals([Any, dict, ContainerMetadata, Metadata, AnyNode, DictConfig, defaultdict]):
            data = torch.load(root/HEAD, map_location='cpu', weights_only=True)
        config = data['cfg']['model']; state = data['model']
        assert config.esm_type == 'esm2_8M_270K' and config.use_esm_attn_map
        cfg = TrunkConfig(num_blocks=config.trunk.num_blocks, max_recycles=config.trunk.max_recycles)
        assert cfg.num_blocks == 0 and cfg.max_recycles == 1
        self.trunk = EsmFoldingTrunk(cfg)
        self.esm_s_combine = nn.Parameter(torch.zeros(7))
        def project(d, out):
            return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, out), nn.ReLU(), nn.Linear(out, out))
        self.esm_s_mlp = project(320, cfg.sequence_state_dim)
        self.esm_z_mlp = project(6*20, cfg.pairwise_state_dim)
        self.embedding = nn.Embedding(23, cfg.sequence_state_dim, padding_idx=0)
        # Confidence/distogram heads are not needed for coordinates. Strict loading
        # still requires every single tensor used in our coordinate path.
        self.load_state_dict({k:state[k] for k in self.state_dict()}, strict=True)
        self.requires_grad_(False).eval()

    @torch.inference_mode()
    def predict(self, model, sequence, vocab, dtype=torch.float32):
        """Fold a sequence into Cα coordinates. No experimental structure needed."""
        sequence = ''.join(sequence.split()).upper()
        if not 1 <= len(sequence) <= 1022 or set(sequence) - set(residue_constants.restype_order_with_x):
            raise ValueError('Expected 1–1022 amino acids (standard one-letter codes or X).')
        device = next(model.parameters()).device
        tokens = torch.tensor([[vocab.index(t) for t in ['<cls>', *sequence, '<eos>']]], device=device)
        esm = model.eval().esm.to(dtype=dtype)
        for block in esm.encoder.layer:
            block.attention.self.rotary_embeddings._seq_len_cached = None
        enc = esm(tokens, output_hidden_states=True, output_attentions=True)
        s = torch.stack(enc.hidden_states, dim=2)[:, 1:-1].float()
        z = torch.stack(enc.attentions, dim=1).permute(0,4,3,1,2).flatten(3,4)[:,1:-1,1:-1].float()
        aa = tokens.new_tensor([[residue_constants.restype_order_with_x[a] for a in sequence]])
        s = self.esm_s_mlp((self.esm_s_combine.softmax(0)[None] @ s).squeeze(2)) + self.embedding(aa)
        pos = torch.arange(aa.size(1), device=aa.device)[None]
        pred = self.trunk(s, self.esm_z_mlp(z), aa, pos, torch.ones_like(aa), None)['positions'][-1,0,:,1]
        return pred.cpu().numpy()

    def score(self, model, sequence, vocab, target, dtype=torch.float32):
        """Optional evaluation, aligned on the experimentally observed residues only."""
        return evaluate_ca(self.predict(model, sequence, vocab, dtype), target)

"""Checkpoint loading and structure evaluation for Lecture 6 (no training loop)."""
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch


def load_fold_assets(sequence, root=Path('assets')):
    """Resolve the experimental trace and pinned ESMFold/MLM checkpoints."""
    from huggingface_hub import hf_hub_download
    from protein_views import reference_ca

    root.mkdir(exist_ok=True, parents=True)
    pdb = root / '1UBQ.pdb'
    if not pdb.exists():
        urlretrieve('https://files.rcsb.org/download/1UBQ.pdb', pdb)

    def asset(folder, repo, revision, filename):
        path = root / folder / filename
        return path if path.exists() else Path(hf_hub_download(repo, filename, revision=revision))

    fold = ('fold', 'facebook/esmfold_v1', '75a3841ee059df2bf4d56688166c8fb459ddd97a')
    head = ('head', 'facebook/esm2_t36_3B_UR50D', '476b639933c8baad5ad09a60ac1a87f987b656fc')
    return (reference_ca(pdb, sequence), asset(*fold, 'pytorch_model.bin').parent,
            asset(*fold, 'config.json'), asset(*head, 'pytorch_model-00002-of-00002.bin'))


def align_ca(pred, target):
    """Kabsch alignment for row vectors: rotation and translation, no reflection."""
    x, y = [np.asarray(a, dtype=np.float64) for a in (pred, target)]
    center = y.mean(0)
    x, y = x - x.mean(0), y - center
    u, _, vt = np.linalg.svd(x.T @ y)
    u[:, -1] *= np.linalg.det(u @ vt)
    return x @ (u @ vt) + center


def fresh_folder(fold_dir, fold_config):
    from transformers import EsmForProteinFolding

    class LectureESMFold(EsmForProteinFolding):
        # Neither the folding trunk nor the MLM objective uses the contact regressor.
        _keys_to_ignore_on_load_missing = [r'^esm\.contact_head\.regression\.(weight|bias)$']

    model = LectureESMFold.from_pretrained(fold_dir, config=str(fold_config))
    return model.float().cuda().eval().requires_grad_(False)


@torch.inference_mode()
def score_fold(folder, sequence, target, stem_dtype=torch.float32):
    """Return Cα RMSD (Å) and aligned coordinates without retaining GPU tensors."""
    folder.eval().esm.to(dtype=stem_dtype)
    # Transformers 4.48 caches RoPE tables by length but not by dtype.
    for layer in folder.esm.encoder.layer:
        layer.attention.self.rotary_embeddings._seq_len_cached = None
    pred = folder.infer(sequence).positions[-1, 0, :, 1]  # atom14: N, CA, C, O, ...
    aligned = align_ca(pred.float().cpu().numpy(), target)
    return float(np.sqrt(np.mean(np.sum((aligned - target)**2, axis=1)))), aligned


def mlm_head(cfg, head_file):
    """Load the pretrained ESM2-3B MLM head omitted from ESMFold."""
    from transformers.models.esm.modeling_esm import EsmLMHead

    state = torch.load(head_file, map_location='cpu', weights_only=True)
    head = EsmLMHead(cfg)
    head.load_state_dict({k.removeprefix('lm_head.'): v for k, v in state.items() if k.startswith('lm_head.')})
    return head.cuda().requires_grad_(False)

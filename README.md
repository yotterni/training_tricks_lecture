# Lecture 6: efficient training and inference

## Run in Colab

1. [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yotterni/training_tricks_lecture/blob/main/06_L_colab.ipynb)
2. Select **Runtime → Change runtime type → T4 GPU** (another CUDA GPU works too).
3. Leave the default `REPO_URL` unchanged. The setup cell clones this public repository, checks out the tested helper revision, and installs `requirements-colab.txt`. No login or bundle upload required.
4. **Run all**. Public model weights and `1UBQ.pdb` download on first use (~48 MB). All training, folding, RMSDs and memory peaks are computed in this session. Results and exported PDB/HTML files live on the runtime's temporary disk.

## What runs

The live comparison is plain FT vs activation checkpointing vs rank-16 LoRA: FP32 **Adam**, effective batch **48**, ten updates per method. If memory is limited, the notebook accumulates gradients over microbatches before a single Adam step. The small model is the published **ESMFold structure-module-only 8M / 270K ablation**, not ESMFold v1's 3B encoder. The sequence encoder and corresponding structure head are pretrained. Select `PDB_ID` and `CHAIN_ID` in the notebook (default `1UBQ:A`; try `1CRN:A`). `pull_protein(id, chain)` returns a sequence; with `with_reference=True` it also returns experimental coordinates for evaluation. `structure.predict(model, sequence, vocab)` folds arbitrary supported sequences without a reference. Unresolved experimental residues are excluded from RMSD, not deleted from the model input.

Training and LoRA implementations are in the notebook. `colab_fold.py` loads and scores the small folding model, `fold_helpers.py` supplies Kabsch alignment, and `protein_views.py` renders the Cα structures without WebGL. The desktop 3B notebook is a separate experiment, not needed by this distribution.

## Distribute without hosting

From this repository, `git bundle create lecture6.bundle main` produces a cloneable snapshot. Send **the notebook and the bundle** together. For this offline Git distribution, clear `REPO_URL` in the setup cell and select the bundle when prompted. For normal use, just share the Colab link above. No model weights or virtual environments are tracked.

Sources: [ESMFold / ESM2](https://github.com/facebookresearch/esm), [ESM2 8M checkpoint](https://huggingface.co/facebook/esm2_t6_8M_UR50D), [ProteinTTT paper](https://arxiv.org/abs/2411.02109), [1UBQ](https://www.rcsb.org/structure/1UBQ).

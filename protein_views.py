"""Presentation helpers for the ubiquitin folding lab. No model or GPU required."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1, seq3
import plotly.graph_objects as go


def reference_ca(path, sequence):
    """Return chain A's experimental Cα coordinates in sequence order."""
    chain = PDBParser(QUIET=True).get_structure('ubq', path)[0]['A']
    residues = [r for r in chain if r.id[0] == ' ']
    if ''.join(seq1(r.resname) for r in residues) != sequence:
        raise ValueError(f'Chain A of {path} does not match the lecture sequence')
    return np.stack([r['CA'].coord for r in residues])


def saved_traces():
    """Aligned Cα traces from the recorded rank-16 experiment."""
    with np.load(Path(__file__).parent / 'assets' / '1ubq_ca_r16.npz') as data:
        return dict(data)


def plot_overlays(traces, rank, label='1UBQ:A'):
    """Plot the aligned structures and their per-residue errors."""
    target = traces['gt']
    coords = np.concatenate(list(traces.values()))
    coords = coords[np.isfinite(coords).all(axis=1)]
    center = (coords.max(0) + coords.min(0)) / 2
    radius = np.ptp(coords, axis=0).max() * 0.53
    fig = plt.figure(figsize=(12, 6), layout='constrained')
    grid = fig.add_gridspec(2, 3, height_ratios=(2, 1))
    deviation = fig.add_subplot(grid[1, :])
    variants = [('before', 'Before adaptation'), ('checkpoint', 'Full encoder + checkpointing'), ('lora', f'LoRA, r={rank}')]
    for col, (key, title) in enumerate(variants):
        ax = fig.add_subplot(grid[0, col], projection='3d')
        ax.set_axis_off(); ax.set_box_aspect((1, 1, 1))
        if key not in traces:
            ax.set_title(title + ': no prediction'); continue
        xyz = traces[key]; dist = np.linalg.norm(xyz - target, axis=1)
        ax.plot(*xyz.T, color=f'C{col}', lw=2)
        ax.plot(*target.T, color='0.25', ls='--', lw=1.2)
        for setlim, mid in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
            setlim(mid - radius, mid + radius)
        ax.set_title(f'{title}\nCα RMSD: {np.sqrt(np.nanmean(dist**2)):.3f} Å')
        deviation.plot(np.arange(1, len(dist) + 1), dist, label=title, color=f'C{col}')
    deviation.set(xlabel=f'{label} sequence position', ylabel='Cα deviation (Å)', ylim=(0, None))
    deviation.legend(); plt.show()


def structure_viewer(traces, sequence, rank, *, live, label='Protein'):
    """Build a rotatable figure and export the aligned PDBs and offline HTML."""
    model_dir = Path(__file__).parent / 'assets' / 'models' / ('live' if live else 'reference_r16')
    model_dir.mkdir(parents=True, exist_ok=True)
    viewer = go.Figure()
    labels = {'gt': f'Experimental {label}', 'before': 'Before adaptation',
              'checkpoint': 'Full encoder + checkpointing', 'full': 'Full encoder',
              'lora': f'LoRA r={rank}', 'lora_fp16': f'LoRA r={rank}, FP16 encoder'}
    colors = {'gt': '#555555', 'before': '#0072B2', 'checkpoint': '#009E73',
              'full': '#CC79A7', 'lora': '#D55E00', 'lora_fp16': '#E69F00'}
    # Use ordinary Plotly scatter (SVG). Its 3D scene would require WebGL.
    center = np.nanmean(traces['gt'], axis=0)
    tilt = np.deg2rad(22)

    def project(xyz, degrees):
        x, y, z = (xyz - center).T
        a = np.deg2rad(degrees)
        horizontal = np.cos(a) * x - np.sin(a) * y
        depth = np.sin(a) * x + np.cos(a) * y
        return horizontal.tolist(), (np.cos(tilt) * z - np.sin(tilt) * depth).tolist()

    models = [(key, xyz) for key, xyz in traces.items() if key in labels]
    for key, xyz in models:
        assert xyz.shape == (len(sequence), 3)
        error = np.linalg.norm(xyz - traces['gt'], axis=1)
        tooltip = [f'{aa}{i} · Cα deviation {d:.2f} Å' for i, (aa, d) in enumerate(zip(sequence, error), 1)]
        px, py = project(xyz, 0)
        viewer.add_scatter(x=px, y=py, mode='lines+markers', name=labels[key], text=tooltip,
                           hovertemplate='%{text}<extra>%{fullData.name}</extra>',
                           line=dict(width=2, color=colors[key]), marker=dict(size=4, color=colors[key]),
                           visible=True if key in ('gt', 'lora') else 'legendonly')
        # Standard PDB columns, chain A; do not invent atoms that were not saved.
        atoms = [f'ATOM  {i:5d}  CA  {seq3(aa).upper()} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}           C'
                 for i, (aa, (x, y, z)) in enumerate(zip(sequence, xyz), 1) if np.isfinite([x,y,z]).all()]
        (model_dir / f'{key}_CA.pdb').write_text('\n'.join(['REMARK  C-ALPHA TRACE ALIGNED TO THE EXPERIMENTAL CHAIN', *atoms, 'TER', 'END', '']))

    steps = []
    for angle in range(0, 361, 10):
        xs, ys = zip(*(project(xyz, angle) for _, xyz in models))
        # Update positions only, leaving legend toggles unchanged.
        steps.append(dict(method='restyle', label=f'{angle}°', args=[dict(x=list(xs), y=list(ys))]))
    radius = max(np.nanmax(np.linalg.norm(xyz - center, axis=1)) for _, xyz in models) * 1.05
    axis = dict(range=[-radius, radius], visible=False, constrain='domain')
    viewer.update_layout(title=f'{label} · aligned Cα models · ' + ('live run' if live else 'saved reference'),
                         xaxis=axis, yaxis=dict(**axis, scaleanchor='x', scaleratio=1),
                         sliders=[dict(currentvalue=dict(prefix='Rotation: '), steps=steps)],
                         height=550, margin=dict(l=15, r=15, b=40, t=50))
    viewer.write_html(model_dir / 'protein.html', include_plotlyjs=True, auto_open=False)
    print('Offline HTML viewer and aligned PDB files:', model_dir.resolve())
    return viewer

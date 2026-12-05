"""Unified chi/Mueller heatmaps for Quantum_EAPT and ChiToMueller CSVs.

Conventions: chi [I,X,Y,Z]; Mueller [S0,S1,S2,S3] = [I,Z,X,Y].
No transpose, normalization, clipping of the numerical data or fitting.
The color range is fixed by default, as in the previous plotting functions.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


class plot_2D_QEAPT:
    """Read and plot chi real/imaginary and Mueller matrices.

    file_name: basename used by Quantum_EAPT.run_all (optional .csv suffix).
    output_dir: directory containing CSVs and destination for PNGs.
    mode=None means unsuffixed files; NTP/CPTP append the corresponding suffix.
    Constructor styling options may be overridden per plotting call.
    run_all(mode='both') reads both sets and displays the figures together.
    """

    PAULI_ORDER = ('I', 'X', 'Y', 'Z')
    STOKES_ORDER = ('S0', 'S1', 'S2', 'S3')
    STOKES_LABELS = tuple(rf'$S_{i}$' for i in range(4))
    _TICKS = np.arange(4)
    _LUMA = np.array([0.2126, 0.7152, 0.0722])

    def __init__(self, file_name, output_dir='.', *, cmap='coolwarm',
                 vmin=-1, vmax=1, figsize=(5, 4), show_labels=True,
                 show_values=True, show_title=True, save=True, dpi=500,
                 show=True, decimals=3, labels_on_top=False):
        if (not isinstance(file_name, str) or not file_name.strip()
                or Path(file_name).name != file_name or '\\' in file_name
                or file_name in ('.', '..')):
            raise ValueError('file_name must be a nonempty basename; use output_dir for folders.')
        self.file_name = file_name[:-4] if file_name.lower().endswith('.csv') else file_name
        if not self.file_name.strip() or self.file_name in ('.', '..'):
            raise ValueError('Invalid filename stem.')
        self.output_dir = Path(output_dir)
        self.options = dict(cmap=cmap, vmin=vmin, vmax=vmax, figsize=figsize,
                            show_labels=show_labels, show_values=show_values,
                            show_title=show_title, save=save, dpi=dpi, show=show,
                            decimals=decimals, labels_on_top=labels_on_top)
        self._style({})
        self.results = {}
        self.saved_paths = {}

    @staticmethod
    def _mode(mode):
        if mode is None:
            return None
        key = str(mode).upper()
        if key not in ('NTP', 'CPTP'):
            raise ValueError("mode must be 'NTP', 'CPTP' or None; use run_all for 'both'.")
        return key

    def _prefix(self, mode):
        key = self._mode(mode)
        return self.file_name if key is None else f'{self.file_name}_{key}'

    @classmethod
    def _read_matrix(cls, path, order):
        """Shared labeled CSV reader; align both axes without transposing."""
        with Path(path).open(newline='', encoding='utf-8-sig') as f:
            rows = [row for row in csv.reader(f) if any(s.strip() for s in row)]
        if len(rows) != 5 or any(len(row) != 5 for row in rows):
            raise ValueError(f'{path}: expected a 5x5 labeled CSV (4x4 numerical matrix).')
        def label(s):
            s = s.strip().upper()
            return s.replace('_', '') if order == cls.STOKES_ORDER else s
        columns = [label(s) for s in rows[0][1:]]
        labels = [label(row[0]) for row in rows[1:]]
        if set(columns) != set(order) or set(labels) != set(order):
            raise ValueError(f'{path}: expected unique row and column labels {order}.')
        try:
            matrix = np.array([row[1:] for row in rows[1:]], dtype=float)
        except ValueError as e:
            raise ValueError(f'{path}: nonnumeric matrix element.') from e
        if not np.isfinite(matrix).all():
            raise ValueError(f'{path}: NaN or Inf in matrix.')
        if tuple(labels) != order or tuple(columns) != order:
            matrix = matrix[np.ix_([labels.index(s) for s in order],
                                   [columns.index(s) for s in order])]
        return matrix

    def load_chi_matrix(self, mode=None):
        """Load the two labeled chi CSV files as one complex 4x4 array."""
        prefix = self._prefix(mode)
        real = self._read_matrix(self.output_dir / f'{prefix}_chi_real.csv', self.PAULI_ORDER)
        imag = self._read_matrix(self.output_dir / f'{prefix}_chi_imag.csv', self.PAULI_ORDER)
        return real + 1j * imag

    def load_mueller_matrix(self, mode=None):
        """Load one labeled real Mueller CSV as a 4x4 array."""
        return self._read_matrix(self.output_dir / f'{self._prefix(mode)}_Mueller.csv',
                                 self.STOKES_ORDER)

    @staticmethod
    def _validate_matrix(matrix, complex_ok=False):
        arr = np.asarray(matrix)
        if not complex_ok and np.iscomplexobj(arr):
            raise ValueError('Mueller matrix must be real.')
        arr = np.asarray(arr, dtype=complex if complex_ok else float)
        if arr.shape != (4, 4) or not np.isfinite(arr).all():
            raise ValueError('Matrix must be finite with shape (4,4).')
        return arr

    def _style(self, overrides):
        unknown = set(overrides) - set(self.options)
        if unknown:
            raise TypeError(f'Unknown plotting options: {sorted(unknown)}')
        opt = self.options | overrides
        if not np.isfinite([opt['vmin'], opt['vmax']]).all() or opt['vmin'] >= opt['vmax']:
            raise ValueError('Require finite vmin < vmax.')
        if not isinstance(opt['decimals'], (int, np.integer)) or opt['decimals'] < 0:
            raise ValueError('decimals must be a nonnegative integer.')
        if not np.isfinite(opt['dpi']) or opt['dpi'] <= 0:
            raise ValueError('dpi must be positive and finite.')
        if (np.shape(opt['figsize']) != (2,) or not np.isfinite(opt['figsize']).all()
                or min(opt['figsize']) <= 0):
            raise ValueError('figsize must contain two positive finite values.')
        # Resolve the colormap once per batch, rather than once per cell.
        opt['cmap'] = plt.get_cmap(opt['cmap'])
        return opt

    @classmethod
    def _render_matrix(cls, ax, matrix, labels, title, opt):
        """Common heatmap, annotations, axes and colorbar for both matrix types."""
        im = ax.imshow(matrix, cmap=opt['cmap'], vmin=opt['vmin'], vmax=opt['vmax'],
                       origin='upper', aspect='equal', interpolation='nearest')
        if opt['show_labels']:
            ax.set_xticks(cls._TICKS, labels=labels)
            ax.set_yticks(cls._TICKS, labels=labels)
            if opt['labels_on_top']:
                ax.xaxis.tick_top()
        else:
            ax.set_xticks([])
            ax.set_yticks([])
        if opt['show_values']:
            # Vectorize colormap/contrast calculation for all 16 cells.
            rgb = im.cmap(im.norm(matrix))[..., :3]
            colors = np.where(rgb @ cls._LUMA < 0.5, 'white', 'black')
            for (i, j), value in np.ndenumerate(matrix):
                ax.text(j, i, f"{value:.{opt['decimals']}f}", ha='center',
                        va='center', color=colors[i, j], fontsize=11)
        if opt['show_title']:
            ax.set_title(title, fontsize=13)
        cbar = ax.figure.colorbar(im, ax=ax, shrink=0.85, pad=0.03)
        cbar.set_ticks(np.linspace(opt['vmin'], opt['vmax'], 5))
        return im

    def _specs(self, mode, kind, matrix):
        prefix = self._prefix(mode)
        name = self._mode(mode) or ''
        if kind == 'chi':
            return [(matrix.real, self.PAULI_ORDER, f'{name} $\\chi$ matrix: Real'.strip(),
                     f'{prefix}_chi_real_2D.png'),
                    (matrix.imag, self.PAULI_ORDER, f'{name} $\\chi$ matrix: Imaginary'.strip(),
                     f'{prefix}_chi_imag_2D.png')]
        return [(matrix, self.STOKES_LABELS, f'{name} Mueller matrix'.strip(),
                 f'{prefix}_Mueller_2D.png')]

    def _plot_many(self, specs, opt):
        """Save each independent figure; show once per call; always close."""
        paths = []
        figures = []
        if opt['save']:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        # Useful for numeric-only loading via run_all(save=False, show=False).
        if not opt['show'] and not opt['save']:
            return paths
        try:
            for data, labels, title, filename in specs:
                fig, ax = plt.subplots(figsize=opt['figsize'])
                figures.append(fig)
                self._render_matrix(ax, data, labels, title, opt)
                fig.tight_layout()
                if opt['save']:
                    path = self.output_dir / filename
                    fig.savefig(path, dpi=opt['dpi'], bbox_inches='tight')
                    paths.append(path)
                if not opt['show']:
                    plt.close(fig)
            if opt['show']:
                plt.show()
        finally:
            for fig in figures:
                plt.close(fig)
        return paths

    def _plot_one(self, mode, kind, matrix, options):
        key = self._mode(mode) or 'single'
        opt = self._style(options)
        if matrix is None:
            matrix = self.load_chi_matrix(mode) if kind == 'chi' else self.load_mueller_matrix(mode)
        matrix = self._validate_matrix(matrix, complex_ok=(kind == 'chi'))
        paths = self._plot_many(self._specs(mode, kind, matrix), opt)
        self.results.setdefault(key, {})[kind] = matrix.copy()
        self.saved_paths.setdefault(key, {})[kind] = paths
        return matrix

    def plot_chi_2D(self, mode=None, *, chi=None, **options):
        """Plot real and imaginary chi separately; return complex 4x4 array.

        If chi is provided, skip CSV loading (e.g. results['NTP']['chi']).
        """
        return self._plot_one(mode, 'chi', chi, options)

    def plot_mueller_2D(self, mode=None, *, M=None, **options):
        """Plot Mueller matrix; return real 4x4 array. M bypasses CSV loading."""
        return self._plot_one(mode, 'mueller', M, options)

    def run_all(self, mode='both', *, matrices=('chi', 'mueller'), **options):
        """Read requested CSVs once each, render, and return mode->matrix dict.

        matrices may be 'chi', 'mueller', 'both', or a sequence of unique kinds.
        mode=None uses unsuffixed CSVs and result key 'single'. No stale cache.
        Each call refreshes self.results and self.saved_paths.
        """
        modes = ('NTP', 'CPTP') if str(mode).lower() == 'both' else (self._mode(mode),)
        if isinstance(matrices, str):
            kinds = ('chi', 'mueller') if matrices.lower() == 'both' else (matrices.lower(),)
        else:
            kinds = tuple(str(k).lower() for k in matrices)
        if not kinds or len(set(kinds)) != len(kinds) or not set(kinds) <= {'chi', 'mueller'}:
            raise ValueError("matrices must select 'chi', 'mueller', or both without duplicates.")
        opt = self._style(options)
        result, groups, specs = {}, {}, []
        # Load all requested inputs first. A missing/malformed CSV prevents partial plotting.
        for m in modes:
            key = m or 'single'
            result[key], groups[key] = {}, {}
            for kind in kinds:
                matrix = self.load_chi_matrix(m) if kind == 'chi' else self.load_mueller_matrix(m)
                result[key][kind] = matrix
                group = self._specs(m, kind, matrix)
                groups[key][kind] = (len(specs), len(specs) + len(group))
                specs.extend(group)
        paths = self._plot_many(specs, opt)
        self.results = {key: {kind: arr.copy() for kind, arr in items.items()}
                        for key, items in result.items()}
        self.saved_paths = {key: {kind: paths[start:end] for kind, (start, end) in items.items()}
                            for key, items in groups.items()}
        return result


# Optional PEP-8 style class name.
Plot2DQEAPT = plot_2D_QEAPT

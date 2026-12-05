"""Convert Quantum_EAPT chi matrices to Mueller matrices (NumPy only).

Conventions: unnormalized Pauli [I,X,Y,Z], Stokes [I,Z,X,Y],
E(rho)=sum chi[m,n] P[m] rho P[n]^dagger.  No transpose of chi.
Default output is normalized by M00, matching the legacy converter.
This does not restore absolute loss removed by EAPT's trace normalization.
"""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np


class ChiToMueller:
    """Instance-based converter with a precomputed 16 x 16 basis transform.

    normalize: divide by M[0,0] by default, as in the uploaded original.
    chi: optional initial chi matrix; call convert() to calculate self.M.
    self.results stores the most recent successful run_all() batch.
    atol, rtol: tolerance for residual imaginary components (before normalization).
    No CP/TP projection is performed; input chi is not modified.
    """
    PAULI_ORDER = ('I','X','Y','Z')
    STOKES_ORDER = ('S0','S1','S2','S3')

    _C = None  # Shared, read-only transform; initialized on first use.

    @classmethod
    def _build_conversion_matrix(cls):
        P, S, _, _ = cls.pauli_stokes_basis()
        # C[mu,nu,m,n] = Tr(S_mu P_m S_nu^dagger P_n^dagger)/2.
        C = 0.5 * np.einsum('uab,mbc,vcd,nda->uvmn',
                             S, P, S.conj().swapaxes(-1,-2),
                             P.conj().swapaxes(-1,-2), optimize=True)
        C = np.ascontiguousarray(C.reshape(16,16))
        C.setflags(write=False)
        return C

    @classmethod
    def _conversion_matrix(cls):
        if cls._C is None:
            cls._C = cls._build_conversion_matrix()
        return cls._C

    def __init__(self, normalize=True, *, chi=None, atol=1e-10, rtol=1e-10):
        self.normalize = bool(normalize)
        self.atol = float(atol)
        self.rtol = float(rtol)
        if not np.isfinite([self.atol,self.rtol]).all() or min(self.atol,self.rtol)<0:
            raise ValueError('Tolerances must be finite and nonnegative.')
        self.chi = None
        self.M = None
        self.results = {}
        self._conversion_matrix()
        if chi is not None:
            self.set_chi(chi)

    @staticmethod
    def pauli_stokes_basis():
        P = np.array([[[1,0],[0,1]], [[0,1],[1,0]],
                      [[0,-1j],[1j,0]], [[1,0],[0,-1]]], complex)
        return P, P[[0,3,1,2]], list(ChiToMueller.PAULI_ORDER), list(ChiToMueller.STOKES_ORDER)

    @staticmethod
    def _validate_chi(chi):
        arr = np.asarray(chi, dtype=complex)
        if arr.ndim < 2 or arr.shape[-2:] != (4,4) or arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError('chi must be finite and nonempty with shape (...,4,4).')
        return arr

    def set_chi(self, chi):
        """Store a copy of input chi, invalidating the previous single result."""
        self.chi = self._validate_chi(chi).copy()
        self.M = None
        return self

    def convert(self, chi=None, *, normalize=None):
        """Convert supplied or stored chi; retain successful input and output."""
        if chi is None:
            if self.chi is None:
                raise ValueError('Supply chi or call set_chi() first.')
            chi = self.chi
        chi = self._validate_chi(chi)
        # Row-major flattening on both input and output, exactly matching C.
        Mc = (chi.reshape(-1,16) @ self._conversion_matrix().T).reshape(chi.shape)
        if not np.isfinite(Mc).all():
            raise FloatingPointError('Nonfinite Mueller matrix after conversion.')
        err = np.max(np.abs(Mc.imag), axis=(-2,-1))
        scale = np.max(np.abs(Mc.real), axis=(-2,-1))
        if np.any(err > self.atol + self.rtol*scale):
            raise ValueError('Mueller matrix has significant imaginary components; check chi and basis.')
        M = Mc.real.copy()
        do_normalize = self.normalize if normalize is None else bool(normalize)
        if do_normalize:
            m00 = M[...,0,0]
            # Positive M00 is required for a nonzero CP channel. Relative guard
            # also allows uniformly tiny, but otherwise valid, raw matrices.
            if np.any((m00 <= 0) | (m00 <= self.rtol*scale)):
                raise ValueError('M00 is nonpositive or too small relative to M; cannot normalize.')
            M /= m00[...,None,None]
        self.chi = chi.copy()
        self.M = M.copy()
        return M

    chi2mueller = convert

    @classmethod
    def _load_labeled_matrix(cls, path):
        with Path(path).open(newline='', encoding='utf-8-sig') as f:
            rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
        if len(rows)!=5 or any(len(r)!=5 for r in rows):
            raise ValueError(f'{path}: expected labeled 4x4 CSV (5 rows x 5 columns).')
        columns = [s.strip().upper() for s in rows[0][1:]]
        labels = [r[0].strip().upper() for r in rows[1:]]
        order = cls.PAULI_ORDER
        if set(columns)!=set(order) or set(labels)!=set(order):
            raise ValueError(f'{path}: expected unique I,X,Y,Z row and column labels.')
        arr = np.array([r[1:] for r in rows[1:]], dtype=float)
        arr = arr[np.ix_([labels.index(s) for s in order],
                        [columns.index(s) for s in order])]
        if not np.isfinite(arr).all():
            raise ValueError(f'{path}: nonfinite matrix elements.')
        return arr

    @classmethod
    def load_chi_from_csv(cls, real_csv_path, imag_csv_path):
        """Load labeled EAPT CSVs, aligning rows/columns by Pauli labels."""
        return cls._load_labeled_matrix(real_csv_path) + 1j*cls._load_labeled_matrix(imag_csv_path)

    def from_csv(self, real_csv_path, imag_csv_path, *, normalize=None):
        return self.convert(self.load_chi_from_csv(real_csv_path, imag_csv_path), normalize=normalize)

    def from_result(self, result, *, normalize=None, allow_failed=False):
        """Convert a single Quantum_EAPT.fit result or results['NTP'/'CPTP']."""
        if 'chi' not in result:
            raise ValueError("Pass a single fit dictionary, e.g. results['NTP'].")
        if 'success' in result and not result['success'] and not allow_failed:
            raise RuntimeError('Fit did not converge; inspect it or use allow_failed=True.')
        return self.convert(result['chi'], normalize=normalize)

    @classmethod
    def save_mueller_csv(cls, M, output_csv_path, *, overwrite=False):
        """Save a real 4x4 Mueller matrix with S0..S3 row and column labels."""
        arr = np.asarray(M)
        if arr.shape!=(4,4) or np.iscomplexobj(arr) or not np.isfinite(arr).all():
            raise ValueError('M must be a finite real 4x4 matrix.')
        path = Path(output_csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w' if overwrite else 'x', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Stokes', *cls.STOKES_ORDER])
            for label,row in zip(cls.STOKES_ORDER,arr):
                writer.writerow([label, *[format(v,'.17g') for v in row]])
        return path

    def save(self, file_name, output_dir='.', *, mode=None, overwrite=False):
        """Save the last single Mueller matrix using the EAPT naming convention."""
        if self.M is None:
            raise RuntimeError('Call convert() before save().')
        prefix = self._prefix(file_name, mode)
        return self.save_mueller_csv(self.M, Path(output_dir)/f'{prefix}_Mueller.csv',
                                     overwrite=overwrite)

    @staticmethod
    def _prefix(file_name, mode=None):
        if (not isinstance(file_name,str) or not file_name.strip() or
                Path(file_name).name!=file_name or '\\' in file_name or file_name in ('.','..')):
            raise ValueError('file_name must be a nonempty basename; use output_dir for folders.')
        stem = file_name[:-4] if file_name.lower().endswith('.csv') else file_name
        if not stem.strip():
            raise ValueError('Empty file_name stem.')
        if mode is None:
            return stem
        key = str(mode).upper()
        if key not in ('NTP','CPTP'):
            raise ValueError('mode must be NTP, CPTP or None.')
        return f'{stem}_{key}'

    def convert_saved(self, file_name, output_dir='.', *, mode=None,
                      save=True, normalize=None, overwrite=False):
        """Load EAPT CSVs by stem, convert, optionally save <prefix>_Mueller.csv.

        mode='NTP'/'CPTP' appends a suffix (run_all(mode='both')).
        mode=None uses file_name exactly (save_chi or single-mode run_all).
        Returns the Mueller ndarray, not the file path.
        """
        prefix = self._prefix(file_name, mode)
        folder = Path(output_dir)
        M = self.from_csv(folder/f'{prefix}_chi_real.csv',
                          folder/f'{prefix}_chi_imag.csv', normalize=normalize)
        if save:
            self.save_mueller_csv(M, folder/f'{prefix}_Mueller.csv', overwrite=overwrite)
        return M

    def run_all(self, file_name, output_dir='.', *, mode='both', save=True,
                normalize=None, overwrite=False):
        """Convert both modes saved by EAPT.run_all(mode='both').

        Returns {'NTP': M_NTP, 'CPTP': M_CPTP}; for a single suffixed
        mode returns {mode: M}; for an unsuffixed stem use mode=None.
        """
        modes = ('NTP','CPTP') if str(mode).lower()=='both' else (mode,)
        results = {('single' if key is None else str(key).upper()):
                   self.convert_saved(file_name, output_dir, mode=key, save=save,
                                      normalize=normalize, overwrite=overwrite)
                   for key in modes}
        self.results = {key: value.copy() for key, value in results.items()}
        return results


# Optional name compatible with the user's previous class naming convention.
chi2Mueller = ChiToMueller

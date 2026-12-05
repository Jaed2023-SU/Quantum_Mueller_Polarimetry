"""Unified polarization-qubit EAPT (CP-only/NTP and CPTP).

Dependencies: numpy, scipy. Python >= 3.10.
Input: headerless Signal,Idler,count (1..6 = H,V,D,A,R,L),
       labeled CSV with those headers, or 6x6 ndarray (Idler rows, Signal columns).
Choi convention: reference/input first, output second; vec(K) uses order='F'.
Chi convention: unnormalized Pauli basis [I,X,Y,Z], E(rho)=sum chi_mn P_m rho P_n^dagger.
NTP is normalized CP-only (Tr J=2), NOT an absolute-loss CP-TNI reconstruction.
Both modes fit raw counts by Poisson deviance (no arbitrary residual weights).
"""
from __future__ import annotations

import csv
import warnings
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares  # type: ignore[import-untyped]


class Quantum_EAPT:
    STATE_ORDER = ("H", "V", "D", "A", "R", "L")
    PAULI_ORDER = ("I", "X", "Y", "Z")
    _EPS = 1e-12  # additive count floor, for finite log at exactly zero

    def __init__(self, counts, bell_state_name="Psi+", *, source_state=None,
                 reference_povms=None, channel_povms=None, accidentals=0.0,
                 exposure=1.0, allow_rank_deficient=False):
        """Create an EAPT instance.

        counts: raw/labeled CSV path or ndarray (6,6), reference=Idler by default.
        source_state: optional calibrated 4x4 trace-one density matrix, [HH,HV,VH,VV]
                      reference first; replaces the ideal Bell state if supplied.
        reference_povms, channel_povms: optional arrays (6,2,2), H,V,D,A,R,L;
                      each is an effect 0<=E<=I (not a single six-outcome POVM).
        accidentals: known expected background counts, scalar or (6,6).
        exposure: known relative exposure/brightness/efficiency factors, scalar
                  or (6,6), strictly positive; 1 for equal acquisition settings.
                  All arrays follow Idler rows, Signal columns.
        allow_rank_deficient: opt in to a potentially non-identifiable model.
        """
        self.counts = self.load_counts(counts)
        if not np.any(self.counts > 0):
            raise ValueError("All counts are zero; the normalized process is not identifiable.")
        self.bell_state_name = bell_state_name
        self.source_state = self._validate_source(
            self.bell_state(bell_state_name) if source_state is None else source_state)
        self.reference_povms = self._validate_effects(reference_povms, "reference_povms")
        self.channel_povms = self._validate_effects(channel_povms, "channel_povms")
        self.accidentals = self._setting_array(accidentals, "accidentals")
        self.exposure = self._setting_array(exposure, "exposure", positive=True)
        self.measurement_operators = self._build_measurement_operators()
        # A real Hermitian basis for design rank, condition number and initial estimate.
        self._basis = self._hermitian_basis()
        self._design = np.einsum("aij,bji->ab", self.measurement_operators,
                                 self._basis).real * self.exposure.ravel()[:, None]
        self.design_rank = int(np.linalg.matrix_rank(self._design))
        self.design_condition = float(np.linalg.cond(self._design))
        if self.design_rank < 16:
            msg = f"Measurement design rank {self.design_rank}/16: general EAPT is not identifiable."
            if not allow_rank_deficient:
                raise ValueError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        elif self.design_condition > 1e8:
            warnings.warn("Ill-conditioned EAPT design; reconstruction may amplify noise.",
                          RuntimeWarning, stacklevel=2)
        self._t_basis = self._cholesky_basis()
        self.results = {}

    # ---------------- Input and polarization conventions ----------------
    @classmethod
    def load_counts(cls, counts):
        """Read notebook raw CSV, labeled CSV, or an Idler x Signal count array.

        Numeric CSV is interpreted by its labels, not by row order. Rejects
        missing/duplicate settings, invalid labels, NaN, negative counts.
        Fractional counts are accepted for noiseless expectation-value tests;
        experimental Poisson observations should be nonnegative integers.
        """
        if not isinstance(counts, (str, Path)):
            arr = np.asarray(counts, dtype=float)
        else:
            with Path(counts).open(newline="", encoding="utf-8-sig") as f:
                rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
            if not rows:
                raise ValueError("Empty count CSV.")
            header = [s.strip().lower() for s in rows[0]]
            if set(header) == {"signal", "idler", "count"} and len(header) == 3:
                indices = [header.index(k) for k in ("signal", "idler", "count")]
                rows = rows[1:]
            else:
                indices = [0, 1, 2]
            arr = np.full((6, 6), np.nan)
            seen = set()
            for row in rows:
                if len(row) != 3:
                    raise ValueError("Expected exactly 3 CSV columns: Signal,Idler,count.")
                s, i, n = [row[k].strip() for k in indices]
                si, ii = cls._state_index(s), cls._state_index(i)
                if (ii, si) in seen:
                    raise ValueError(f"Duplicate setting: Signal={s}, Idler={i}.")
                seen.add((ii, si))
                arr[ii, si] = float(n)
            if len(seen) != 36:
                raise ValueError(f"Expected 36 unique settings, found {len(seen)}.")
        if arr.shape != (6, 6) or not np.all(np.isfinite(arr)) or np.any(arr < 0):
            raise ValueError("Counts must be a finite nonnegative 6x6 matrix.")
        return arr.copy()

    @classmethod
    def _state_index(cls, label):
        label = str(label).strip().upper()
        if label in cls.STATE_ORDER:
            return cls.STATE_ORDER.index(label)
        try:
            number = float(label)  # also handles np.savetxt scientific notation
        except ValueError as exc:
            raise ValueError(f"Invalid polarization label: {label!r}") from exc
        if number not in (1, 2, 3, 4, 5, 6):
            raise ValueError(f"Invalid polarization number: {label!r}")
        return int(number) - 1

    @staticmethod
    def ket(label):
        states = {"H": [1, 0], "V": [0, 1], "D": [1, 1], "A": [1, -1],
                  "R": [1, -1j], "L": [1, 1j]}
        v = np.array(states[label.upper()], dtype=complex)
        return v / np.linalg.norm(v)

    @classmethod
    def projector(cls, label):
        v = cls.ket(label)
        return np.outer(v, v.conj())

    @classmethod
    def projector_list(cls):
        return np.array([cls.projector(s) for s in cls.STATE_ORDER])

    @staticmethod
    def bell_state(name="Psi+"):
        key = name.strip().lower().replace(" ", "").replace("_", "")
        key = key.replace("plus", "+").replace("minus", "-")
        vectors = {"phi+": [1, 0, 0, 1], "phi-": [1, 0, 0, -1],
                   "psi+": [0, 1, 1, 0], "psi-": [0, 1, -1, 0]}
        if key not in vectors:
            raise ValueError("Use Phi+, Phi-, Psi+, or Psi-.")
        v = np.array(vectors[key], dtype=complex) / np.sqrt(2)
        return np.outer(v, v.conj())

    @staticmethod
    def pauli_stokes_basis():
        P = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]],
                      [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)
        return P, P[[0, 3, 1, 2]], ["I", "X", "Y", "Z"], ["S0", "S1", "S2", "S3"]

    @staticmethod
    def _setting_array(value, name, positive=False):
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 0:
            arr = np.full((6, 6), float(arr))
        if arr.shape != (6, 6) or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be a finite scalar or 6x6 array.")
        if np.any(arr < 0) or (positive and np.any(arr == 0)):
            raise ValueError(f"{name} must be {'strictly positive' if positive else 'nonnegative'}.")
        return arr.copy()

    @staticmethod
    def _validate_source(value):
        rho = np.asarray(value, complex)
        if (rho.shape != (4, 4) or not np.all(np.isfinite(rho)) or
                not np.allclose(rho, rho.conj().T, atol=1e-9, rtol=0) or
                not np.isclose(np.trace(rho), 1, atol=1e-9, rtol=0)):
            raise ValueError("source_state must be a Hermitian trace-one 4x4 matrix.")
        rho = (rho + rho.conj().T) / 2
        if np.min(np.linalg.eigvalsh(rho)) < -1e-9:
            raise ValueError("source_state must be PSD.")
        return rho.copy()

    @classmethod
    def _validate_effects(cls, value, name):
        if value is None:
            return cls.projector_list()
        arr = np.asarray(value, complex)
        if (arr.shape != (6, 2, 2) or not np.all(np.isfinite(arr)) or
                not np.allclose(arr, arr.conj().swapaxes(-1, -2), atol=1e-9, rtol=0)):
            raise ValueError(f"{name} must contain six Hermitian 2x2 effects.")
        arr = (arr + arr.conj().swapaxes(-1, -2)) / 2
        eig = np.linalg.eigvalsh(arr)
        if eig.min() < -1e-9 or eig.max() > 1 + 1e-9:
            raise ValueError(f"Each effect in {name} must satisfy 0 <= E <= I.")
        return arr.copy()

    # ---------------- Common direct Choi forward model ----------------
    def _build_measurement_operators(self):
        """F such that p_a=Tr(F_a J); includes the 1/2 for ideal Bell states.

        rho_src = sum_ij R_ij (x) |i><j|, J_ij = E(|i><j|).
        F = C.T (x) E_signal, C_ij=Tr(E_ref R_ij).
        Works for a calibrated, non-maximally entangled source as well.
        """
        rho = self.source_state.reshape(2, 2, 2, 2)  # ref,in,ref',in'
        F = []
        for Er in self.reference_povms:
            C = np.einsum("ba,aibj->ij", Er, rho)
            for Es in self.channel_povms:
                F.append(np.kron(C.T, Es))
        return np.asarray(F)

    @staticmethod
    def _hermitian_basis():
        result = []
        for i in range(4):
            E = np.zeros((4, 4), complex); E[i, i] = 1
            result.append(E)
        for i in range(4):
            for j in range(i + 1, 4):
                E = np.zeros((4, 4), complex); E[i,j] = E[j,i] = 1/np.sqrt(2)
                result.append(E)
                E = np.zeros((4, 4), complex); E[i,j] = 1j/np.sqrt(2); E[j,i] = -1j/np.sqrt(2)
                result.append(E)
        return np.asarray(result)

    @staticmethod
    def _cholesky_basis():
        # Same parameter order as original NTP: diagonal, then columns, real/imag.
        result = []
        for i in range(4):
            E = np.zeros((4, 4), complex); E[i,i] = 1; result.append(E)
        for j in range(4):
            for i in range(j+1, 4):
                E = np.zeros((4, 4), complex); E[i,j] = 1; result.append(E)
                result.append(1j*E)
        return np.asarray(result)

    @staticmethod
    def kraus_to_choi(kraus):
        B = np.column_stack([np.asarray(K).reshape(4, order="F") for K in kraus])
        return B @ B.conj().T

    @staticmethod
    def choi_to_kraus(J, tol=0.0):
        """Spectral conversion for external use/initialization, not fitting loop."""
        J = np.asarray(J, complex)
        vals, vecs = np.linalg.eigh((J + J.conj().T)/2)
        if vals.min() < -1e-9:
            raise ValueError("J is not PSD.")
        return [np.sqrt(v)*u.reshape(2, 2, order="F")
                for v, u in zip(vals, vecs.T) if v > tol]

    @staticmethod
    def partial_trace_output_from_choi(J):
        return np.trace(np.asarray(J).reshape(2, 2, 2, 2), axis1=1, axis2=3)

    @staticmethod
    def apply_channel_second_qubit(rho_2q, kraus):
        out = np.zeros((4, 4), complex)
        for K in kraus:
            op = np.kron(np.eye(2), K)
            out += op @ rho_2q @ op.conj().T
        return (out + out.conj().T)/2

    @classmethod
    def kraus_to_chi(cls, kraus):
        P = cls.pauli_stokes_basis()[0]
        a = np.array([[np.trace(p.conj().T @ K)/2 for p in P] for K in kraus])
        return a.T @ a.conj()

    @classmethod
    def chi_tp_matrix(cls, chi):
        P = cls.pauli_stokes_basis()[0]
        return sum(chi[m,n]*(P[n].conj().T @ P[m]) for m in range(4) for n in range(4))

    def predict_coincidences(self, J, intensity):
        """Expected counts, including calibrated exposure and known background."""
        p = np.einsum("aij,ji->a", self.measurement_operators, J).real.reshape(6,6)
        return intensity * self.exposure * np.maximum(p, 0) + self.accidentals

    # ---------------- NTP and CPTP parameterizations and derivatives ----------------
    def _ntp_factor(self, t, derivative=False):
        T = np.einsum("k,kij->ij", t, self._t_basis)
        norm = np.linalg.norm(T)
        if norm == 0:
            raise FloatingPointError("Zero Cholesky factor.")
        B = np.sqrt(2)*T/norm
        if not derivative:
            return B, None
        c = np.einsum("ij,kij->k", T.conj(), self._t_basis).real / norm**2
        dB = np.sqrt(2)/norm*(self._t_basis - c[:,None,None]*T)
        return B, dB

    @staticmethod
    def _pack_complex(A):
        return np.r_[A.real.ravel(), A.imag.ravel()]

    @staticmethod
    def _cptp_factor(t, n_kraus, derivative=False):
        size = 4*n_kraus
        A = (t[:size] + 1j*t[size:]).reshape(2*n_kraus, 2)
        Q, R = np.linalg.qr(A, mode="reduced")
        diag = np.diag(R)
        phase = np.divide(diag, np.abs(diag), out=np.ones(2,complex), where=np.abs(diag)>0)
        # Canonical QR: R has nonnegative real diagonal.
        Q = Q*phase[None,:]; R = phase.conj()[:,None]*R
        # Vectorize each 2x2 block in column-major convention.
        B = Q.reshape(n_kraus,2,2).transpose(0,2,1).reshape(n_kraus,4).T
        if not derivative:
            return B, None
        # dQ = (I-QQ^H)dA R^-1 + Q S, with S skew-Hermitian.
        # Valid where A has full column rank. A is initialized full-rank.
        if np.min(np.abs(np.diag(R))) < 1e-14*np.linalg.norm(A):
            raise FloatingPointError("Rank-deficient QR parameterization; try another start.")
        E = np.eye(size).reshape(size,2*n_kraus,2)
        dA = np.concatenate((E,1j*E),axis=0)
        Y = dA @ np.linalg.inv(R)
        X = Q.conj().T @ Y
        L = np.tril(X,-1)
        S = L - L.conj().swapaxes(-1,-2)
        idx = np.arange(2)
        S[:,idx,idx] = 1j*np.diagonal(X,axis1=-2,axis2=-1).imag
        dQ = Y - Q @ X + Q @ S
        dB = dQ.reshape(2*size,n_kraus,2,2).transpose(0,1,3,2).reshape(2*size,n_kraus,4).transpose(0,2,1)
        return B, dB

    @staticmethod
    def _factor_kraus(B):
        return [B[:,k].reshape(2,2,order="F").copy() for k in range(B.shape[1])]

    def _factor(self, t, mode, n_kraus, derivative=False):
        return (self._ntp_factor(t, derivative) if mode == "NTP" else
                self._cptp_factor(t, n_kraus, derivative))

    # ---------------- Poisson deviance and analytic Jacobian ----------------
    @staticmethod
    def _poisson_residual(mu, n):
        """Signed sqrt Poisson deviance; returns residual and dr/dmu.

        For n>0 and mu~n use series to avoid cancellation. n=0 is explicit.
        Squared residual sum is twice the negative log-likelihood difference
        relative to the saturated model (up to the additive numerical floor).
        """
        r = np.empty_like(mu); dr = np.empty_like(mu)
        zero = n == 0
        r[zero] = np.sqrt(2*mu[zero]); dr[zero] = 1/r[zero]
        pos = ~zero
        m, y = mu[pos], n[pos]
        u = (m-y)/y
        small = np.abs(u)<1e-4
        rp = np.empty_like(u); dp = np.empty_like(u)
        z = u[small]
        # 2*(u-log(1+u))/u^2 = 1 - 2u/3 + u^2/2 - ...
        f = np.sqrt(1-2*z/3+z*z/2-2*z**3/5+z**4/3)
        rp[small] = np.sqrt(y[small])*z*f
        dp[small] = 1/(np.sqrt(y[small])*(1+z)*f)
        k = ~small
        # Use log(m)-log(y), not log1p(u), near m=0.
        dev = 2*(m[k]-y[k] + y[k]*(np.log(y[k])-np.log(m[k])))
        rp[k] = np.sign(u[k])*np.sqrt(np.maximum(dev, 0))
        dp[k] = (1-y[k]/m[k])/rp[k]
        r[pos], dr[pos] = rp, dp
        return r, dr

    def _evaluate(self, x, mode, n_kraus, scale, derivative=False):
        B, dB = self._factor(x[:-1], mode, n_kraus, derivative)
        J = B @ B.conj().T
        alpha = scale*np.exp(x[-1])
        p = np.einsum("aij,ji->a", self.measurement_operators, J).real
        signal = alpha*self.exposure.ravel()*np.maximum(p,0)
        mu = signal + self.accidentals.ravel() + self._EPS
        r, dr = self._poisson_residual(mu, self.counts.ravel())
        if not derivative:
            return r
        dJ = dB @ B.conj().T + B @ dB.conj().swapaxes(-1,-2)
        dp = np.einsum("aij,kji->ak",self.measurement_operators,dJ).real
        dp[p<0,:] = 0  # derivative of round-off clipping
        dmu = alpha*self.exposure.ravel()[:,None]*dp
        dmu = np.column_stack((dmu,signal))  # derivative wrt log intensity
        return dr[:,None]*dmu

    def _initial_choi(self):
        # Linear inversion ONLY for initialization; likelihood uses raw counts.
        w = np.linalg.lstsq(self._design, (self.counts-self.accidentals).ravel(), rcond=None)[0]
        W = np.einsum("k,kij->ij",w,self._basis)
        eig, U = np.linalg.eigh((W+W.conj().T)/2)
        eig = np.maximum(eig,0)
        if eig.sum() <= 0:
            return np.eye(4,dtype=complex)/2
        J = (U*(2*eig/eig.sum()))@U.conj().T
        # Strictly positive start, even for rank-one true channels.
        return (1-1e-4)*J + 1e-4*np.eye(4)/2

    def _initial_params(self, J, mode, n_kraus):
        if mode == "NTP":
            T = np.linalg.cholesky(J/2)
            return np.einsum("kij,ij->k", self._t_basis.conj(),T).real
        vals, vecs = np.linalg.eigh(J)
        ks = [np.sqrt(max(vals[i],0))*vecs[:,i].reshape(2,2,order="F")
              for i in np.argsort(vals)[-n_kraus:]]
        A = np.vstack(ks)
        # Small regularization of INITIAL matrix only; QR enforces TP exactly.
        A[:2,:] += 1e-8*np.eye(2)
        return self._pack_complex(A)

    @staticmethod
    def _mode(mode):
        key = str(mode).strip().upper().replace("_","-")
        if key in ("CP", "CP-ONLY", "NTP"):
            return "NTP"
        if key == "CPTP":
            return key
        raise ValueError("mode must be 'NTP' (CP-only) or 'CPTP'.")

    def fit(self, mode="NTP", *, n_kraus=4, n_starts=2, seed=1,
            max_nfev=2000, ftol=1e-10, xtol=1e-10, gtol=1e-10,
            verbose=0):
        """Fit one channel; return a result dict and store it in self.results.

        NTP: normalized Cholesky factor, 16 real parameters + log intensity.
        CPTP: QR Kraus isometry, 8*n_kraus real parameters + log intensity.
        n_kraus is used only for CPTP; 4 is the unrestricted qubit model.
        n_starts: linear-inversion start, mixed identity start, then random starts.
        Both modes use the same Poisson deviance and analytic Jacobian.
        Nonlinear optimization does not certify global optimality.
        """
        mode = self._mode(mode)
        if not isinstance(n_kraus,(int,np.integer)) or not 1<=n_kraus<=4:
            raise ValueError("n_kraus must be an integer from 1 to 4.")
        if not isinstance(n_starts,(int,np.integer)) or n_starts<1:
            raise ValueError("n_starts must be a positive integer.")
        if mode == "NTP" and n_kraus != 4:
            raise ValueError("n_kraus is configurable only in CPTP mode.")
        rng = np.random.default_rng(seed)
        v = np.eye(2).reshape(4,order="F")
        J_identity = .999*np.outer(v,v.conj())+.001*np.eye(4)/2
        starts = [self._initial_choi(),J_identity]
        while len(starts)<n_starts:
            B = rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))
            J = B@B.conj().T
            starts.append(2*J/np.trace(J).real)
        scale = max(float(self.counts.sum()/9),1.0)
        candidates, failures = [], []
        for J0 in starts[:n_starts]:
            t = self._initial_params(J0,mode,n_kraus)
            B,_ = self._factor(t,mode,n_kraus)
            prob = self.predict_coincidences(B@B.conj().T,1)-self.accidentals
            alpha0 = max(float((self.counts-self.accidentals).sum()/max(prob.sum(),1e-30)),scale*1e-6)
            log_alpha = np.clip(np.log(alpha0/scale),-49,49)
            x0 = np.r_[t, log_alpha]
            lower = np.r_[np.full(t.size,-np.inf),-50.]
            upper = np.r_[np.full(t.size,np.inf),50.]
            try:
                opt = least_squares(self._evaluate,x0,jac=lambda x, m, r, s: self._evaluate(x,m,r,s,True),
                                    args=(mode,n_kraus,scale),method="trf",bounds=(lower,upper),
                                    max_nfev=max_nfev,ftol=ftol,xtol=xtol,gtol=gtol,verbose=verbose)
            except (FloatingPointError,np.linalg.LinAlgError) as exc:
                failures.append(str(exc)); continue
            if np.isfinite(opt.cost):
                candidates.append(opt)
        if not candidates:
            raise RuntimeError(f"All optimization starts failed: {failures}")
        # Lowest objective regardless of status; do not silently label a failed fit successful.
        opt = min(candidates,key=lambda o:o.cost)
        if not opt.success:
            warnings.warn(f"{mode} optimizer did not converge: {opt.message}",RuntimeWarning,stacklevel=2)
        B,_ = self._factor(opt.x[:-1],mode,n_kraus)
        J = B@B.conj().T
        kraus = self._factor_kraus(B)
        chi = self.kraus_to_chi(kraus)
        alpha = float(scale*np.exp(opt.x[-1]))
        G = sum(K.conj().T@K for K in kraus)
        eig = np.linalg.eigvalsh(G)
        partial = self.partial_trace_output_from_choi(J)
        pdl = float(10*np.log10(eig[-1]/eig[0])) if eig[0]>0 else np.inf
        predicted = self.predict_coincidences(J,alpha)
        output = self.apply_channel_second_qubit(self.source_state,kraus)
        diag = {"min_choi_eigenvalue":float(np.linalg.eigvalsh(J)[0]),
                "min_chi_eigenvalue":float(np.linalg.eigvalsh(chi)[0]),
                "trace_choi":float(np.trace(J).real),"trace_chi":float(np.trace(chi).real),
                "kraus_tp_error":G-np.eye(2),"choi_tp_error":partial-np.eye(2),
                "chi_tp_error":self.chi_tp_matrix(chi)-np.eye(2),
                "tp_error_norm":float(np.linalg.norm(G-np.eye(2))),
                "trace_nonincreasing_matrix":np.eye(2)-G,
                "min_tni_eigenvalue":float(1-eig[-1]),
                "diattenuation":float((eig[-1]-eig[0])/eig.sum()),"PDL_dB":pdl,
                "design_rank":self.design_rank,"design_condition":self.design_condition,
                "rho_out_trace":float(np.trace(output).real)}
        result = {"mode":mode,"chi":chi,"J":J,"kraus":kraus,"rho_out":output,
                  "predicted":predicted,"intensity":alpha,"fval":float(2*opt.cost),
                  "poisson_deviance":float(2*opt.cost),"diagnostics":diag,"result":opt,
                  "success":bool(opt.success),"start_costs":[float(2*o.cost) for o in candidates],
                  "start_failures":failures,"n_kraus":len(kraus)}
        self.results[mode] = result
        return result

    # ---------------- Common CSV export ----------------
    def save_chi(self, file_name: str, output_dir=".", *, mode=None,
                 overwrite=True, allow_failed=False):
        """Save <file_name>_chi_real.csv and <file_name>_chi_imag.csv.

        Both have header Pauli,I,X,Y,Z and row labels I,X,Y,Z.
        Select mode explicitly if both NTP and CPTP were fitted.
        Returns {'real': Path, 'imag': Path}. No rounding or trace renormalization.
        """
        if mode is None:
            if len(self.results)!=1:
                raise ValueError("Specify mode='NTP' or 'CPTP' (and fit it first).")
            mode = next(iter(self.results))
        mode = self._mode(mode)
        if mode not in self.results:
            raise RuntimeError(f"Run fit('{mode}') before saving.")
        fit = self.results[mode]
        if not fit["success"] and not allow_failed:
            raise RuntimeError("Refusing to save unconverged fit; inspect result or use allow_failed=True.")
        if not isinstance(file_name,str) or not file_name.strip() or Path(file_name).name != file_name or file_name in ('.','..') or '\\' in file_name:
            raise ValueError("file_name must be a nonempty basename; use output_dir for folders.")
        if file_name.lower().endswith('.csv'):
            file_name = file_name[:-4]
        if not file_name.strip():
            raise ValueError("Empty filename stem.")
        folder = Path(output_dir); folder.mkdir(parents=True,exist_ok=True)
        paths = {part:folder/f"{file_name}_chi_{part}.csv" for part in ("real","imag")}
        if not overwrite and any(p.exists() for p in paths.values()):
            raise FileExistsError(f"Output already exists: {paths}; use overwrite=True to replace.")
        chi = fit["chi"]
        for part, matrix in (("real",chi.real),("imag",chi.imag)):
            with paths[part].open("w" if overwrite else "x",newline="",encoding="utf-8") as f:
                writer=csv.writer(f); writer.writerow(["Pauli",*self.PAULI_ORDER])
                for label,row in zip(self.PAULI_ORDER,matrix):
                    writer.writerow([label,*[format(v,".17g") for v in row]])
        return paths

    def run_all(self, mode="both", *, file_name=None, output_dir=".",
                overwrite=True, **fit_options):
        """Fit one or both modes and optionally save chi CSVs. Returns mode->fit dict.

        When mode='both', file_name='sample' saves sample_NTP_chi_*.csv and
        sample_CPTP_chi_*.csv. Fit options apply to both (use n_kraus=4 for both).
        """
        modes = ("NTP","CPTP") if str(mode).lower()=="both" else (self._mode(mode),)
        result = {}
        for key in modes:
            result[key] = self.fit(key,**fit_options)
        if file_name is not None:
            for key in modes:
                stem = file_name[:-4] if file_name.lower().endswith('.csv') else file_name
                name = f"{stem}_{key}" if len(modes)==2 else stem
                result[key]["saved_paths"] = self.save_chi(name,output_dir,mode=key,overwrite=overwrite)
        return result

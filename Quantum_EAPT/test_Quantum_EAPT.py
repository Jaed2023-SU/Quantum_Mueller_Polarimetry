"""Synthetic regression tests; run with python test_Quantum_EAPT.py."""
import csv
import tempfile
from pathlib import Path
import numpy as np
from Quantum_EAPT import Quantum_EAPT as E

rng = np.random.default_rng(2026)
P = E.projector_list()
I = np.eye(2, dtype=complex)

def data(ks, src, ref=P, sig=P, alpha=10000, bg=0, exposure=1):
    out = E.apply_channel_second_qubit(src,ks)
    p = np.array([[np.trace(np.kron(a,b)@out).real for b in sig] for a in ref])
    return alpha*np.maximum(p,0)*exposure+bg

def check_fit(obj, mode, truth, tol=5e-6, **options):
    fit = obj.fit(mode, **options)
    err = np.linalg.norm(fit['J']-truth)
    print(mode,'success',fit['success'],'J error',f'{err:.3g}', 'deviance',f"{fit['fval']:.3g}",'nfev',fit['result'].nfev, flush=True)
    assert fit['success'] and err<tol
    assert fit['diagnostics']['min_choi_eigenvalue']>-1e-10
    assert abs(np.trace(fit['J'])-2)<1e-10
    if mode=='CPTP': assert fit['diagnostics']['tp_error_norm']<1e-12
    assert np.linalg.norm(E.kraus_to_choi(fit['kraus'])-fit['J'])<1e-12
    assert np.linalg.norm(E.chi_tp_matrix(fit['chi'])-sum(k.conj().T@k for k in fit['kraus']))<1e-12
    return fit

# raw notebook CSV and labeled shuffled CSV
with tempfile.TemporaryDirectory() as folder:
    folder=Path(folder)
    raw=np.array([(s,i,100*s+i) for s in range(1,7) for i in range(1,7)])
    path=folder/'raw.csv'; np.savetxt(path,raw,delimiter=',')
    expected=np.array([[100*s+i for s in range(1,7)] for i in range(1,7)])
    assert np.array_equal(E.load_counts(path),expected)
    lab=folder/'labeled.csv'
    with lab.open('w',newline='') as f:
        wr=csv.writer(f); wr.writerow(['Signal','Idler','count'])
        for s,i,n in raw[rng.permutation(36)]: wr.writerow([E.STATE_ORDER[s-1],E.STATE_ORDER[i-1],n])
    assert np.array_equal(E.load_counts(lab),expected)
    print('Raw/labeled CSV mapping passed',flush=True)

    # arbitrary complex full rank channel; tests all Bell choices and save format
    A=rng.normal(size=(8,2))+1j*rng.normal(size=(8,2)); Q,_=np.linalg.qr(A)
    ks=[Q[2*k:2*k+2] for k in range(4)]; J=E.kraus_to_choi(ks)
    for bell in ['Psi+','Psi-','Phi+','Phi-']:
        src=E.bell_state(bell); n=data(ks,src)
        obj=E(n,bell)
        assert np.allclose(obj.predict_coincidences(J,10000),n,atol=1e-9)
        for mode in ['NTP','CPTP']: check_fit(obj,mode,J)
        print('Bell',bell,'passed',flush=True)
    paths=obj.save_chi('test',folder,mode='NTP')
    re=np.loadtxt(paths['real'],delimiter=',',skiprows=1,usecols=(1,2,3,4)); im=np.loadtxt(paths['imag'],delimiter=',',skiprows=1,usecols=(1,2,3,4))
    assert np.array_equal(re+1j*im,obj.results['NTP']['chi'])
    assert paths['real'].read_text().splitlines()[0]=='Pauli,I,X,Y,Z'
    print('Chi export roundtrip passed',flush=True)

# Rank one: nontrivial complex unitary, exact zero counts for identity
for K in [I,np.array([[1,1j],[1j,1]])/np.sqrt(2)]:
    J=E.kraus_to_choi([K]); obj=E(data([K],E.bell_state('Psi+')))
    for mode in ['NTP','CPTP']: check_fit(obj,mode,J,tol=2e-5)
# Genuine non-TP normalized filter (same absolute scale convention as legacy)
K=np.diag(np.sqrt([1.4,.6])); J=E.kraus_to_choi([K]); obj=E(data([K],E.bell_state()))
a=check_fit(obj,'NTP',J,tol=2e-5); b=obj.fit('CPTP')
assert b['success'] and b['fval']>a['fval']+1 and abs(a['diagnostics']['PDL_dB']-10*np.log10(1.4/.6))<1e-3
print('PDL separation passed',flush=True)

# Calibrated nonideal complex source, unequal effects and exposure, background
v=np.array([0,np.sqrt(.6),1j*np.sqrt(.4),0]); src=.95*np.outer(v,v.conj())+.05*np.eye(4)/4
ref=P*np.linspace(.7,.95,6)[:,None,None]; sig=P*np.linspace(.6,.99,6)[:,None,None]
bg=rng.uniform(.1,5,(6,6)); exp=rng.uniform(.8,1.2,(6,6))
n=data(ks,src,ref,sig,bg=bg,exposure=exp)
obj=E(n,source_state=src,reference_povms=ref,channel_povms=sig,accidentals=bg,exposure=exp)
assert np.allclose(obj.predict_coincidences(E.kraus_to_choi(ks),10000),n,atol=1e-9)
for mode in ['NTP','CPTP']:
    J=E.kraus_to_choi(ks); check_fit(obj,mode,J)
    t=obj._initial_params(obj._initial_choi(),mode,4); x=np.r_[t,.1]
    fun=lambda xx:obj._evaluate(xx,mode,4,10000)
    ana=obj._evaluate(x,mode,4,10000,True)
    h=1e-6
    num=np.column_stack([(fun(x+h*e)-fun(x-h*e))/(2*h) for e in np.eye(len(x))])
    e=np.linalg.norm(ana-num)/np.linalg.norm(num)
    print(mode,'Jacobian relative error',e,flush=True); assert e<1e-5

# Finite-shot-noise case: NTP optimum no worse than CPTP optimum (up to solver tolerance)
obj=E(rng.poisson(n),source_state=src,reference_povms=ref,channel_povms=sig,accidentals=bg,exposure=exp)
results=obj.run_all(); assert all(r['success'] for r in results.values()); assert results['NTP']['fval']<=results['CPTP']['fval']+1e-6
print('Noisy nested-model comparison',[(k,v['fval'],v['diagnostics']['PDL_dB']) for k,v in results.items()],flush=True)
# End-to-end notebook output -> both fits -> four user-named CSV files.
with tempfile.TemporaryDirectory() as folder:
    folder=Path(folder)
    expected=data(ks,E.bell_state())
    counts=rng.poisson(expected)
    raw=np.array([(s+1,i+1,counts[i,s]) for s in range(6) for i in range(6)])
    csv_path=folder/'notebook.csv'; np.savetxt(csv_path,raw,delimiter=',')
    obj=E(csv_path)
    res=obj.run_all('both',file_name='sample',output_dir=folder)
    assert all(v['success'] for v in res.values())
    assert len(list(folder.glob('sample_*_chi_*.csv')))==4
    for mode in ('NTP','CPTP'):
        paths=res[mode]['saved_paths']
        assert paths['real'].name==f'sample_{mode}_chi_real.csv'
        assert paths['imag'].name==f'sample_{mode}_chi_imag.csv'
    try:
        obj.save_chi('sample_NTP',folder,mode='NTP')
    except FileExistsError:
        pass
    else:
        raise AssertionError('Expected overwrite protection')
    print('End-to-end raw CSV -> both modes -> four CSV outputs passed',flush=True)
# Rank-restricted CPTP and invalid input.
obj=E(data([I],E.bell_state()))
check_fit(obj,'CPTP',E.kraus_to_choi([I]),n_kraus=1)
for bad in (np.zeros((6,6)),np.full((6,6),np.nan),np.ones((5,6))):
    try:
        E(bad)
    except ValueError:
        pass
    else:
        raise AssertionError('Expected invalid data rejection')
try:
    E(np.ones((6,6)),source_state=np.eye(4)/4)
except ValueError:
    pass
else:
    raise AssertionError('Expected non-faithful input rejection')
print('Input validation passed',flush=True)
print('ALL TESTS PASSED',flush=True)

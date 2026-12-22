"""Figures 4 and 5 of the paper: the MATLAB figures of 2026-12-12 against an independent NumPy/SciPy replay of both first trials.
Usage: python3 compare_figures.py DIR_OF_MATLAB_EPS DIR_OF_REPLAY_CSV   (from the top folder: python3 checks/compare_figures.py figures checks/data)"""
import sys,os,csv,numpy as np
eps,cs=sys.argv[1:3]
def paths(fn):
    """points of all stroked paths with more than 8 points, in drawing order"""
    L=open(fn,errors='surrogateescape').read().split('\n'); st=next(i for i,l in enumerate(L) if l.startswith('%%EndPageSetup')); cur=[]; res=[]
    for l in L[st:]:
        s=l.split()
        if s==['N']: cur=[]
        elif len(s)==3 and s[2] in('M','L'):
            try: cur.append((float(s[0]),float(s[1])))
            except ValueError: pass
        elif s==['S'] and len(cur)>8: res.append(np.array(cur))
    return res
def table(fn):
    r=list(csv.reader(open(os.path.join(cs,fn)))); return {h:np.array([float(q[i]) for q in r[1:]]) for i,h in enumerate(r[0])}
z=lambda y:(128-y)/(128-89.905)*50; v=lambda y:(141.585-y)/(179.792-141.585)*10
P=paths(os.path.join(eps,'quadrotor_benchmark.eps')); T=table('fig4_first_trial_replay.csv'); print('Figure 4:',len(P),'curves with',sorted({len(p) for p in P}),'points')
D=[]
for n,(i,j) in {'iSCD-MHE':(1,6),'N-MHE':(4,9)}.items():
    d=np.abs(z(P[i][1:,1])-T[n+' z']).max(),np.abs(v(P[j][1:,1])-T[n+' zdot']).max(); D+=d; print(f'  {n}, k=1..120: largest difference {d[0]:.2e} m, {d[1]:.2e} m/s')
A=lambda y:(89-y)/(89-64.5)*2; B=lambda y:(248-y)/(248-216.71)*2
P=paths(os.path.join(eps,'reactor_constrained.eps')); T=table('fig5_first_trial_replay.csv'); print('Figure 5:',len(P),'curves with',sorted({len(p) for p in P}),'points')
for n,i in(('constrained',1),('unconstrained',3)):
    d=np.abs(A(P[i][1:,1])-T[n+' pA']).max(),np.abs(B(P[4+i][1:,1])-T[n+' pB']).max(); D+=d; print(f'  {n}, k=1..60: largest difference {d[0]:.2e} atm, {d[1]:.2e} atm')
print('PASS all differences are below 2e-3, the resolution of the EPS coordinates is about 1e-3' if max(D)<2e-3 else f'FAIL the largest difference is {max(D):.2e}, above 2e-3'); sys.exit(0 if max(D)<2e-3 else 1)

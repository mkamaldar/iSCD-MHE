"""Randomized tests of Proposition 2(i), Theorem 2, and Corollary 1 (NumPy, written from the text of the paper).
1. Proposition 2(i): odd continuous h with h(x) strictly between y and (x/x*)^2 y.
2. Theorem 2 and Corollary 1 with D = P cap X_r for r in (0,inf], state constraints, relaxation, inexact QP solutions,
   and the arrival-cost matrices of (27) or an arbitrary sequence with P_k >= p.
Usage: python3 random_tests.py
Equation numbers are those of the version of the paper of December 2026."""
import numpy as np, time
from numpy.linalg import inv, solve
rng=np.random.default_rng(104); out=[]
def check(n,ok,info=''): out.append(ok); print(('PASS ' if ok else 'FAIL ')+n+(' | '+info if info else ''),flush=True)
# ---------- Proposition 2(i): h(x) strictly between y and (x/x*)^2 y for x>0, x != x*
bad=0; osc=0; worst=0; inc=0; rel=True; rl=True
for t in range(3000):
    xs=10**rng.uniform(-1,1); y=10**rng.uniform(-1,1); a=rng.uniform(0,6.28,2); w=rng.uniform(.2,5,2); lam=rng.uniform(.02,.98)
    s=lambda x: .5+.49*np.sin(w[0]*np.log(x)+a[0])*np.cos(w[1]*np.log(x)+a[1])      # in (0,1)
    def h(x):
        z=abs(x); e=2*lam*s(z) if t%2 else 2*s(z)                                    # exponent in (0,2): h = y (z/x*)^e
        return np.sign(x)*y*(z/xs)**e if z!=xs else np.sign(x)*y
    rho=lambda tt: abs(np.log(y/((h(xs*np.exp(tt))/(xs*np.exp(tt)))*xs)))               # rho(t) = |ln(y/(C(x* e^t) x*))| of the proof
    tg=np.r_[-np.logspace(-3,1,60),np.logspace(-3,1,60)]; rl&= all(rho(q)<abs(q) for q in tg) and rho(0.)<=1e-14          # rho(0) = 0 up to rounding
    x=rng.choice([-1,1])*xs*10**rng.uniform(-3,3); ok=True; sg=[]
    for i in range(200000):
        xn=y*x/h(x)
        if i>0:
            ok&= xn>0 and abs(np.log(xn/xs))<=abs(np.log(x/xs))*(1+1e-12)+1e-15; sg.append(np.sign(xn-xs))
            si=abs(np.log(x/xs)); rel&= min(abs(abs(np.log(xn/xs))-rho(si)),abs(abs(np.log(xn/xs))-rho(-si)))<=1e-9*(1+si)   # s_{i+1} in {rho(s_i), rho(-s_i)}
        x=xn
        if abs(x-xs)<1e-9*xs: break
    worst=max(worst,abs(x-xs)/xs); bad+=not ok; osc+=len(set(sg)-{0})>1
check('Prop. 2(i): positivity and nonincreasing |ln(xi_i/x*)|',bad==0,f'3000 maps, of which {osc} yield iterates on both sides of x*')
check('Prop. 2(i), proof: rho(0)=0, rho(t)<|t| on a grid of t != 0, and s_{i+1} in {rho(s_i), rho(-s_i)}',bool(rel and rl),'3000 maps')
check('Prop. 2(i): convergence',worst<1e-6,f'largest relative distance to x* at termination {worst:.1e}')
xs,y=2.,3.; x=5.
for _ in range(51): x=y*x/(y*(x/xs)**2)
check('Prop. 2(i): for h(x)=(x/x*)^2 y the frozen update has period two',abs(x-xs**2/5.)<1e-12,f'iterate 51 = {x:.6f} = x*^2/xi_0')
okc=True
for _ in range(1000):
    xs=10**rng.uniform(-1,1); y=10**rng.uniform(-1,1); x0=rng.choice([-1,1])*xs*10**rng.uniform(-2,2); x=x0
    hq=lambda x: np.sign(x)*y*(x/xs)**2
    for i in range(1,41):
        x=y*x/hq(x); okc&= abs(x-(xs**2/abs(x0) if i%2 else abs(x0)))<=1e-9*abs(x)
check('Paragraph after Prop. 2: for h(x)=(x/x*)^2 y on [0,oo), extended as an odd map, the sequence alternates between x*^2/|xi_0| and |xi_0|',bool(okc),'1000 initial estimates of both signs')
hm=30.; y=hm*np.tanh(1/3); xs=10.; g=np.r_[np.linspace(1e-6,9.999,4000),np.linspace(10.001,1e4,40000)]
for nm,f in(('tanh',lambda x:hm*np.tanh(x/hm)),('clipped',lambda x:np.minimum(x,hm))):
    yy=f(xs); lo=np.minimum(yy,(g/xs)**2*yy); hi=np.maximum(yy,(g/xs)**2*yy); check(f'Prop. 2(i): hypothesis for the {nm} map of Example 1 with x*=10 on a grid',bool(np.all((f(g)>lo)&(f(g)<hi))))
# Definition 1, example: n=p=1, C(x)=x, x_k=1, O_{k,1}(xi)=xi_0^2
r_=rng.uniform(0,1,1000); x0=1+r_*rng.uniform(-1,1,1000); check('Example after Definition 1: O_{k,1} >= (1-r)^2 on the tube of radius r<1',bool(np.all(x0**2>=(1-r_)**2-1e-15)))
rr=np.r_[rng.uniform(0,1,499),1.,rng.uniform(1,50,500)]; mn=np.array([min(q*q for q in np.r_[np.linspace(1-r1,1+r1,20001),np.clip(0.,1-r1,1+r1)]) for r1 in rr])   # grid and the point of [1-r,1+r] nearest to zero
check('Example after Definition 1: the minimum of xi_0^2 over [1-r,1+r] is (1-r)^2 for r<1 and zero for r>=1',bool(np.all(abs(mn-np.where(rr<1,(1-rr)**2,0))<=8*np.finfo(float).eps)),'1000 radii, of which one equals 1, grid of 20001 points and the point nearest to zero')
# Abstract and Section 1: true states must lie in the state constraint set. Counterexample:
# f(x)=x, h(x)=x, P=[0,oo), x_k=-1, w=v=0, Q=R=1, P_s=10, l=2, r=1. All hypotheses except x_k in P hold, and (52) fails.
al=2.; g2=np.sqrt(1/al+(1/np.sqrt(al)+1)**2); ce=np.sqrt(g2**2/10); U=[ce**(k-2) for k in range(2,40)]
check('Counterexample for true states outside P: c_e = lambda_e < 1 and U_k <= r = 1, whereas all points of P have error at least 1 > c_e U_k',bool(ce<1 and max(U)<=1 and all(1>ce*u for u in U)),f'gamma_2^2 = {g2**2:.4f}, c_e = {ce:.4f}')
# ---------- Theorem 2 and Corollary 1, n=p=1
def boxqp(H,g,lo,hi,x):
    x=np.clip(x,lo,hi)
    for _ in range(300):
        gr=H@x-g; fr=~(((x<=lo)&(gr>0))|((x>=hi)&(gr<0)))
        if not fr.any() or abs(gr[fr]).max()<1e-12*max(1,abs(g).max()): break
        d=np.zeros_like(x); d[fr]=-solve(H[np.ix_(fr,fr)],gr[fr]); tt=1.; q0=.5*x@H@x-g@x
        while True:
            xn=np.clip(x+tt*d,lo,hi)
            if .5*xn@H@xn-g@xn<=q0+1e-4*gr@(xn-x)+1e-14*abs(q0) or tt<1e-12: break
            tt/=2
        if abs(xn-x).max()<1e-16: break
        x=xn
    return x
cnt={}; viol=0; tight=[]; act=0; T0=time.time()
for trial in range(6000):
    kind=rng.choice(['r=inf, P=[lo,hi]','r<inf, P=[lo,hi]','r<inf, P=R']); inexact=rng.random()<.4; arbP=rng.random()<.3
    l=int(rng.integers(2,6)); K=l+25; Xl,Xh=np.sort(rng.uniform(-1,1,2)); m=rng.choice([0,rng.uniform(0,.3)])
    Pl,Ph=(Xl-m,Xh+m*rng.random()) if 'P=[' in kind else (-np.inf,np.inf)
    r=np.inf if 'inf, P' in kind and kind.startswith('r=') else 10**rng.uniform(-2,0)
    Dl,Dh=max(Pl,Xl-r),min(Ph,Xh+r)
    a0=rng.uniform(-1.2,1.2); ea=10**rng.uniform(-6,-2)*rng.choice([-1,1]); b=rng.uniform(-1,1); eb=10**rng.uniform(-6,-2); c0=rng.uniform(.5,3); ec=10**rng.uniform(-6,-2)
    A=lambda x: a0+ea*x; B=lambda x: b+eb*x; C=lambda x: c0+ec*x; ub=rng.uniform(0,1); q=rng.uniform(.3,1); Qb=q*rng.uniform(1,2); rr=rng.uniform(.3,1)
    ab=max(abs(A(Dl)),abs(A(Dh)),1e-9); cb=max(abs(C(Dl)),abs(C(Dh))); Am=0 if A(Dl)*A(Dh)<=0 else min(abs(A(Dl)),abs(A(Dh))); Cm=min(C(Dl),C(Dh))
    if Cm<=0: continue
    Rk=rr*rng.uniform(1,2,K+2); Qk=rng.uniform(q,Qb,K+2); al=Cm**2/(2*rr)*sum(Am**(2*i) for i in range(l))
    xX=max(abs(Xl),abs(Xh)); Lf=abs(ea)*xX+abs(eb)*ub; Lh=abs(ec)*xX
    sig=lambda N: np.sqrt(sum(ab**(2*i) for i in range(N-1))); aN=max(1,ab)**(l-1); st=np.sqrt(sum(sig(j)**2 for j in range(1,l+1)))
    gam=np.sqrt(aN**2/al+Qb*(cb*aN*st/np.sqrt(al*rr)+sig(l))**2); J=lambda w,v: (l-1)*w**2/q+l*v**2/rr; th=gam*np.sqrt(J(Lf,Lh)); mu=max(1,ab+Lf)
    if mu*th>=1: continue
    p=mu**2*gam**2/(1-mu**2*th**2)*10**rng.uniform(.01,3); ce=np.sqrt(th**2+gam**2/p); le=mu*ce; qa=max(0,p-q); P0=p*rng.uniform(1,3)
    # true run inside X: the disturbance is what keeps the state in X
    x=np.zeros(K+2); w=np.zeros(K+2); u=rng.uniform(-ub,ub,K+2); x[1]=rng.uniform(Xl,Xh); sw=10**rng.uniform(-4,0) if r<np.inf else 1.
    for k in range(1,K+1):
        f=A(x[k])*x[k]+B(x[k])*u[k]; z=f+sw*r*.02*rng.standard_normal() if r<np.inf else rng.uniform(Xl,Xh); x[k+1]=min(max(z,Xl),Xh); w[k]=x[k+1]-f
    sv=(r*.02*sw if r<np.inf else 10**rng.uniform(-3,2)); v=sv*rng.standard_normal(K+2); Y=C(x)*x+v
    phi=rng.uniform(.2,1); rho=int(rng.integers(1,8)); eps=1e-9
    s0=(min(r,1)*rng.uniform(0,.9)) if r<np.inf else 5.
    xi0=np.clip(x[1:l+1]+rng.uniform(-s0,s0,l),Pl,Ph); xb=x[1]+rng.uniform(-s0,s0); P=P0
    tau=(10**rng.uniform(-8,-1,K+2)*(min(r,1)/gam)**2 if inexact else np.zeros(K+2))
    # U_k needs the disturbances alone: test hypothesis (v) first
    E=max(abs(x[1]-xb),abs(x[1:l+1]-xi0).max()); U=E; ok=U<=r; Us={l:U}; eb_={}
    for k in range(l,K+1):
        wb=abs(w[k+1-l:k]).max(); vb=abs(v[k+1-l:k+1]).max(); eb_[k]=gam*np.sqrt(J(wb,vb))/(1-th)+gam*np.sqrt(tau[k])/(1-th); U=le*U+mu*eb_[k]+abs(w[k]); Us[k+1]=U
        ok&= U<=r
    if not ok: continue
    cnt[kind+(', inexact' if inexact else '')]=cnt.get(kind+(', inexact' if inexact else ''),0)+1; narb=globals().get('narb',0)+arbP
    for k in range(l,K+1):
        s=np.arange(k+1-l,k+1); xi=xi0.copy(); er=lambda z: abs(x[s]-z).max(); Ek=max(abs(x[s[0]]-xb),er(xi)); tol=1e-9*(1+Us[k])
        inD=lambda z: z.min()>=Dl-1e-12 and z.max()<=Dh+1e-12; bnd=max(Us[k],ce*Us[k]+eb_[k])
        viol+= Ek>Us[k]+tol or er(xi)>bnd+tol or not inD(xi)
        for it in range(rho):
            T=np.eye(l); 
            for i in range(l-1): T[i+1,i]=-A(xi[i])
            Cc=np.diag(C(xi)); W=np.diag(np.r_[1/P,1/Qk[s[:-1]]]); Ri=np.diag(1/Rk[s]); thv=np.r_[xb,[B(xi[i])*u[s[i]] for i in range(l-1)]]
            H=T.T@W@T+Cc@Ri@Cc; g=T.T@W@thv+Cc@Ri@Y[s]; z=boxqp(H,g,Pl,Ph,xi); act+= (z<=Pl).any() or (z>=Ph).any()
            if tau[k]>0:                                              # feasible point with cost at most min + tau_k
                V=lambda c: c@H@c-2*g@c; d=rng.standard_normal(l); d/=np.sqrt(d@H@d); t_=np.sqrt(tau[k])
                while True:
                    zz=np.clip(z+t_*d,Pl,Ph)
                    if V(zz)<=V(z)+tau[k]: break
                    t_*=.7
                z=zz
            dl=np.linalg.norm(z-xi); viol+= er(z)>ce*Us[k]+eb_[k]+tol or not inD(z); tight.append(er(z)/(ce*Us[k]+eb_[k])); xi=xi+phi*(z-xi); viol+= er(xi)>bnd+tol or not inD(xi)
            if dl<eps: break
        P=Qk[s[0]]+qa+A(z[0])**2/(1/P+C(z[0])**2/Rk[s[0]]) if not arbP else p*10**rng.uniform(0,2); assert P>=p*(1-1e-12)
        xb=z[1]; xi0=np.r_[z[1:],np.clip(A(z[-1])*z[-1]+B(z[-1])*u[k],Pl,Ph)]
check('Theorem 2 and Corollary 1: statements (i), (ii), (iii) in all windows',viol==0,f'{sum(cnt.values())} runs of 26 windows, {narb} with an arbitrary sequence of arrival-cost matrices, {act} QP solutions with an active constraint, largest error/bound ratio {max(tight):.3f}')
for k in sorted(cnt): print('     ',k,cnt[k])
print(f'{sum(out)} of {len(out)} checks pass, {time.time()-T0:.0f} s')

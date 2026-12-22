"""Independent floating-point replay of the statements and examples of the paper (NumPy alone, written from the text of the paper).
It does not replace the MATLAB logs or the interval-arithmetic check of Example 2.
Usage: python3 replay_examples.py [fast|all]      ('all' adds Monte Carlo runs with NumPy draws, about 4 min)
Equation numbers are those of the version of the paper of December 2026."""
import sys, time, numpy as np
from numpy.linalg import norm, inv, solve, eigvalsh
out=[]
def check(name,ok,info=''): out.append(ok); print(('PASS ' if ok else 'FAIL ')+name+(' | '+info if info else ''),flush=True)
# ---------- constants (40), (45), (50)
def consts(a,c,LA,LB,LC,xX,ub,q,Q,r,al,l):
    Lf=LA*xX+LB*ub; Lh=LC*xX; sig=lambda N: np.sqrt(sum(a**(2*i) for i in range(N-1)))
    aN=max(1,a)**(l-1); s=sig(l); st=np.sqrt(sum(sig(j)**2 for j in range(1,l+1)))
    gam=np.sqrt(aN**2/al+Q*(c*aN*st/np.sqrt(al*r)+s)**2)   # (45)
    Om=lambda w,v: gam*np.sqrt((l-1)*w**2/q+l*v**2/r); th=Om(Lf,Lh); mu=max(1,a+Lf)
    fl=mu**2*gam**2/(1-mu**2*th**2) if mu*th<1 else np.inf
    return dict(gam=gam,th=th,mu=mu,Om=Om,floor=fl)
def gam97(a,c,Q,r,al,l):                                  # an equivalent form of (45) with the auxiliary symbol psi
    sig=lambda N: np.sqrt(sum(a**(2*i) for i in range(N-1))); s=sig(l); st=np.sqrt(sum(sig(j)**2 for j in range(1,l+1)))
    psi=max(1,a)**(l-1)/np.sqrt(al*r); return np.sqrt(r*psi**2+Q*(c*psi*st+s)**2)
def ric(P,A,C,Q,R,qa):                                   # (27)
    n=len(P); return Q+qa*np.eye(n)+A@P@A.T-A@P@C.T@inv(C@P@C.T+R)@C@P@A.T
def ric29(P,A,C,Q,R,qa):                                 # (29)
    n=len(P); return Q+qa*np.eye(n)+A@inv(inv(P)+C.T@inv(R)@C)@A.T
# ---------- constants and scalar statements
def changed():
    rng=np.random.default_rng(96); e=0; f=True; com=[]; rec=True; n6=0; i1=1e99; i2=0; g1=1e99; idn=0; c1p=True; sm=0; pd=1e99
    for t in range(4000):
        n=rng.integers(1,4); p=rng.integers(1,n+1); l=int(rng.integers(max(2,-(-n//p)),7)); qa=rng.choice([0,1e-3,1.,50.])
        G=lambda k: (lambda X:X@X.T+.05*np.eye(k))(rng.standard_normal((k,k)))
        A=[rng.uniform(.2,1.3)*np.linalg.qr(rng.standard_normal((n,n)))[0]@np.diag(rng.uniform(.3,1,n)) for _ in range(l)]
        C=[rng.standard_normal((p,n))*rng.uniform(.1,3) for _ in range(l)]; Q=[G(n) for _ in range(l)]; R=[G(p) for _ in range(l)]
        P=[G(n)*10**rng.uniform(-2,4)]
        for j in range(l):
            X=ric(P[j],A[j],C[j],Q[j],R[j],qa); Y=ric29(P[j],A[j],C[j],Q[j],R[j],qa); e=max(e,norm(X-Y)/norm(Y)); P.append((Y+Y.T)/2)
        uq=min(eigvalsh(x)[0] for x in Q); f&=all(eigvalsh(x)[0]>=min(eigvalsh(P[0])[0],uq+qa)*(1-1e-9) for x in P)
        a=max(norm(x,2) for x in A); c=max(norm(x,2) for x in C); bq=max(norm(x,2) for x in Q); r=min(eigvalsh(x)[0] for x in R)
        O=np.zeros((n,n)); Ph=np.eye(n)
        for j in range(l): O+=Ph.T@C[j].T@inv(R[j])@C[j]@Ph; Ph=A[j]@Ph
        al=eigvalsh(O)[0]
        if al<1e-8: continue
        Fi=[np.eye(n)]
        for j in range(l): Fi.append(A[j]@Fi[-1])          # telescoping identity in the proof of Proposition 6
        Qa=[q+qa*np.eye(n) for q in Q]; De=[inv(P[j+1]-Qa[j])-inv(P[j+1]) for j in range(l)] if min(np.linalg.cond(x) for x in A)<1e6 else None
        S=Fi[l].T@inv(P[l])@Fi[l]+sum(Fi[j+1].T@De[j]@Fi[j+1] for j in range(l)); idn=max(idn,norm(O+inv(P[0])-S)/norm(O+inv(P[0])))
        d=consts(a,c,0,0,0,0,0,uq,bq,r,al,l)             # L_f=L_h=0: smallest right-hand side of (55) for these data
        if qa==0: n6+=1; com.append(min(eigvalsh(x)[0] for x in P[1:])/d['floor'])
        pu=1.01*d['floor']; rec&= d['mu']*np.sqrt(d['th']**2+d['gam']**2/pu)<1
        sm=max(sm,abs(d['gam']/gam97(a,c,bq,r,al,l)-1)); pd=min(pd,min(eigvalsh(P[j+1]-Q[j]-qa*np.eye(n)-(pl0:=eigvalsh(P[j+1])[0]-norm(Q[j],2)-qa)*np.eye(n))[0] for j in range(l)))
        ss=sum(a**(2*i) for i in range(l-1)); cp=a**2*max(1,a)**(2*l-2)/al; pl=min(eigvalsh(x)[0] for x in P[1:])
        i1=min(i1,d['floor']/(cp+(1+ss)*bq)); i2=max(i2,pl/(cp+(1+ss)*(bq+qa))); g1=min(g1,d['gam']**2*al)
        L=10**rng.uniform(-4,1,3); dd=consts(a,c,L[0],L[1],L[2],1.,1.,uq,bq,r,al,l)
        if dd['floor']<np.inf: Lf=L[0]+L[1]; Lh=L[2]; c1p&= al>(l-1)*Lf**2/uq+l*Lh**2/r and dd['floor']>1/al
    check('(27) equals (29) with q_a',e<1e-6,f'max relative difference {e:.1e}')
    check('Prop. 5(i) with q_a on 4000 random sequences',f)
    check('Prop. 5(ii): p above (55) yields (C1)',rec)
    check('q_a=0: common lower bound of P_2..P_{l+1} is less than (55)',max(com)<1,f'{n6} sequences, largest ratio {max(com):.3f}')
    check('Prop. 6, left inequality of (56): (55) exceeds c_p+(1+sigma^2) qbar',i1>1,f'smallest ratio {i1:.3f}')
    check('Prop. 6, right inequality of (56): common lower bound of P_2..P_{l+1} is below c_p+(1+sigma^2)(qbar+q_a)',i2<1,f'largest ratio {i2:.3f}')
    check('Proof of Prop. 6: telescoping identity',idn<1e-6,f'max relative difference {idn:.1e}')
    check('(45) equals its equivalent form with the auxiliary symbol psi',sm<1e-12,f'max relative difference {sm:.1e}')
    check('Proof of Prop. 6: P_{j+1}-Q_{a,j} >= (p-qbar_a) I with p=lambda_min(P_{j+1}), qbar_a=||Q_j||+q_a',pd>-1e-6,f'smallest eigenvalue of the difference {pd:.1e}')
    check('(45) implies gamma_l^2 >= 1/alpha_l',g1>=1,f'min gamma^2 alpha = {g1:.3f}')
    check('(C1) implies p > 1/alpha_l and alpha_l > Jbar(L_f,L_h)',c1p)
    d=[consts(1.1,1.,.1,0,.1,1.,0,1,1,1,al,4)['th'] for al in (1e-2,1e-4,1e-6)]
    check('theta_l grows as alpha_l^(-1/2) when alpha_l->0: factor 10 per factor 1/100',abs(d[2]/d[1]-10)<.1,str(np.round(d,1).tolist()))
# ---------- Fig. 1, Remark 1
def small():
    hm=30.;h=lambda x:hm*np.tanh(x/hm);hp=lambda x:1/np.cosh(x/hm)**2;y=h(10.);c=g=45.;L=[]
    for _ in range(2): c=y*c/h(c); g=g+(y-h(g))/hp(g); L.append((c,g))
    check('Fig. 1 iterates',[f'{L[0][0]:.1f}',f'{L[0][1]:.1f}',f'{L[1][0]:.1f}',f'{L[1][1]:.1f}']==['16.0','-51.9','10.5','268.0'],str(np.round(L,2).tolist()))
    check('Sec. 3.2 derivative 0.0704',abs(1-hp(10.)/(y/10)-.0704)<5e-5)
    T=np.eye(2); Wk=np.diag([100.,1.]); H2=T.T@Wk@T+np.eye(2); g2=T.T@Wk@np.array([1.,0.]); x2=solve(H2,g2)
    check('Remark 1: H_2(0), g_2(0), QP solution',np.allclose(H2,np.diag([101,2])) and np.allclose(g2,[100,0]) and np.allclose(x2,[100/101,0]))
    d=consts(1,1,0,0,0,0,0,1,1,1,2,2); f=lambda p:(p-.5)/2-1; q=2.2; P=4.; mn=4.
    for _ in range(200): P=1+q+P/(1+P); mn=min(mn,P)
    check('Prop. 6 on x+=x+w, y=x+v, l=2 (exercise): (55) is p>2+sqrt2; for p=4, (56) yields q_a>0.75 and the exact threshold is 2.2',abs(d['floor']-2-np.sqrt(2))<1e-12 and abs(f(4)-.75)<1e-12 and mn>=4-1e-12 and 1+2.19+.8<4)
    d=consts(1,1,0,0,0,0,0,1,1,1,1,2); check('Remark 1',abs(d['gam']**2-5)<1e-12 and 100/101>np.sqrt(5/6),'gamma_2^2=5, 100/101 > sqrt(5/6)')
# ---------- Example 2
def ex2():
    Ts=.02;mb=.005;vs=.0005;l=3;K=200;r=.05;xX=.25;xD=.30;wb=1e-5
    A=lambda x:np.array([[1,Ts],[-Ts,1+Ts*mb*(1-x[0]**2)]]);B=np.array([0,Ts]);C=lambda x:np.array([[1+vs*x[0]**2,0]]);u=lambda k:.05*np.cos(.5*k*Ts)
    X=np.zeros((K+2,2));X[1]=[.15,-.10];W=np.zeros((K+2,2));Y=np.zeros(K+2)
    for k in range(1,K+1):
        ph=3*np.pi/4-(k-1)*np.pi/2;W[k]=wb*np.array([np.cos(ph),np.sin(ph)]);Y[k]=(C(X[k])@X[k])[0]+(-1)**(k+1)*wb;X[k+1]=A(X[k])@X[k]+B*u(k)+W[k]
    am=1e9
    for k in range(l,K+1):
        O=np.zeros((2,2));Ph=np.eye(2)
        for j in range(1-l,1): G=C(X[k+j])@Ph;O+=G.T@G;Ph=A(X[k+j])@Ph
        am=min(am,eigvalsh(O)[0])
    ab=np.sqrt(1+Ts**2)+Ts*mb;cb=1+vs*xD**2;LA=2*Ts*mb*xD;LC=2*vs*xD
    Lo=np.sqrt(sum((ab**i*LC+(i*ab**(i-1) if i else 0)*cb*LA)**2 for i in range(l)));a3=(np.sqrt(8.00079e-4)-Lo*r)**2
    d=consts(ab,cb,LA,0,LC,xX,.05,1,1,1,a3,l)
    check('Ex. 2 constants',norm(X[1:K+2],axis=1).max()<.181 and am>=8.00079e-4 and a3>7.9829e-4 and d['gam']<72.07 and d['mu']*d['th']<.0095 and d['floor']<5.20e3,f"max|x|={norm(X[1:K+2],axis=1).max():.4f} alpha_o={am:.6e} alpha_3={a3:.4e} mu*theta={d['mu']*d['th']:.5f} floor={d['floor']:.1f}")
    def run(qa):
        P=(1+qa)*np.eye(2);xb=X[1]+.02*np.ones(2)/np.sqrt(2);xi=np.array([X[l+j]+[.02,-.02] for j in range(1-l,1)]);p=qa if qa>0 else 1.
        ce=np.sqrt(d['th']**2+d['gam']**2/p);le=d['mu']*ce;U=.02*np.sqrt(2);E0=[];E1=[];Rh=[];rt=1e9;Um=U
        for k in range(l,K+1):
            er=lambda z:max(norm(X[k+1-l+i]-z[i]) for i in range(l));E0.append(er(xi));w=max(norm(W[k+j]) for j in range(1-l,0));eb=d['Om'](w,wb)/(1-d['th']);Rr=ce*U+eb;Rh.append(Rr)
            for it in range(20):
                T=np.eye(2*l);Cb=np.zeros((l,2*l));th=np.zeros(2*l);th[:2]=xb;Wt=np.eye(2*l);Wt[:2,:2]=inv(P)
                for i in range(l):
                    Cb[i,2*i:2*i+2]=C(xi[i])
                    if i<l-1:T[2*i+2:2*i+4,2*i:2*i+2]=-A(xi[i]);th[2*i+2:2*i+4]=B*u(k+1-l+i)
                z=solve(T.T@Wt@T+Cb.T@Cb,T.T@Wt@th+Cb.T@Y[k+1-l:k+1]).reshape(l,2);dl=norm(z-xi);xi=z;E1.append(er(z));rt=min(rt,Rr/er(z))
                if dl<1e-10:break
            P=ric(P,A(z[0]),C(z[0]),np.eye(2),np.eye(1),qa);xb=z[1].copy();xi=np.vstack([z[1:],A(z[-1])@z[-1]+B*u(k)])
            if le<1:U=le*U+d['mu']*eb+norm(W[k]);Um=max(Um,U)
        return ce,le,max(E0+E1),max(E1),min(Rh),max(Rh),rt,Um,d['mu']*d['Om'](wb,wb)/(1-d['th'])+wb
    s=run(2.5e6);check('Ex. 2, p=q_a=2.5e6',s[0]<.0466 and s[1]<.0466 and s[2]<=.0283 and s[3]<=.00036 and s[4]>=.0017 and s[5]<=.0030 and s[6]>4.7 and s[7]<=r and s[8]<.0017 and .0476<(1-s[1])*r,'ce,le,e(i>=0),e(i>=1),rhs,ratio,U,dbar='+str([float(f'{v:.5g}') for v in s]))
    s=run(1e4);check('Ex. 2, p=q_a=1e4: lambda_e, error, U_k <= r, and dbar < (1-lambda_e) r',s[1]<.721 and s[3]<=.00281 and s[7]<=r and s[8]<(1-s[1])*r and 1e4>=d['floor'],f'le={s[1]:.5f} e={s[3]:.6f} max U={s[7]:.5f} dbar={s[8]:.5f} (1-le)r={(1-s[1])*r:.5f}')
    s=run(0.);check('Ex. 2, q_a=0',s[3]<=.0151,f'e={s[3]:.6f}')
# ---------- models and estimators of Examples 1 and 3
class Quad:
    Ts=.05;g=9.81;cd=.25/1.5;hm=30.;Q=np.diag([1e-3,5e-2]);R=np.array([[.5]])
    def __init__(s,sens):s.s=sens
    def u(s,k):return s.g+.5*np.sin(k+1)
    def f(s,x,k):return np.array([x[0]+s.Ts*x[1],x[1]+s.Ts*(s.u(k)-s.g-s.cd*x[1]*abs(x[1]))])
    def A(s,x,k):return np.array([[1,s.Ts],[0,1-s.Ts*s.cd*abs(x[1])]])
    def F(s,x,k):return np.array([[1,s.Ts],[0,1-2*s.Ts*s.cd*abs(x[1])]])
    def h(s,x,k):return np.array([s.hm*np.tanh(x[0]/s.hm) if s.s=='tanh' else min(max(x[0],-s.hm),s.hm)])
    def C(s,x,k):z=x[0];return np.array([[1. if (z==0 or (s.s!='tanh' and abs(z)<=s.hm)) else s.h(x,k)[0]/z,0.]])
    def H(s,x,k):return np.array([[1/np.cosh(x[0]/s.hm)**2 if s.s=='tanh' else float(abs(x[0])<s.hm),0.]])
class Reac:
    Ts=.1;kr=.16;Q=1e-4*np.eye(2);R=np.array([[1e-2]])
    def f(s,x,k):q=s.kr*s.Ts*x[0]**2;return np.array([x[0]-2*q,x[1]+q])
    def A(s,x,k):a=s.kr*s.Ts*x[0];return np.array([[1-2*a,0],[a,1]])
    def F(s,x,k):a=s.kr*s.Ts*x[0];return np.array([[1-4*a,0],[2*a,1]])
    def h(s,x,k):return np.array([x[0]+x[1]])
    def C(s,x,k):return np.array([[1.,1.]])
    H=C
def boxqp(H,g,lo,hi,x):
    x=np.clip(x,lo,hi)
    for _ in range(200):
        gr=H@x-g;fr=~(((x<=lo)&(gr>0))|((x>=hi)&(gr<0)))
        if not fr.any() or norm(gr[fr],np.inf)<1e-11*max(1,norm(g,np.inf)):break
        d=np.zeros_like(x);d[fr]=-solve(H[np.ix_(fr,fr)],gr[fr]);t=1.;q0=.5*x@H@x-g@x
        while True:
            xn=np.clip(x+t*d,lo,hi)
            if .5*xn@H@xn-g@xn<=q0+1e-4*gr@(xn-x)+1e-13*abs(q0) or t<1e-12:break
            t/=2
        if norm(xn-x,np.inf)<1e-15:x=xn;break
        x=xn
    return x
def mhe(M,Y,x0,P0,l,rho=15,eps=1e-6,gn=False,jac=False,ls=False,qa=0.,phi=1.,box=None):
    K=len(Y)-1;n=2;Qi=inv(M.Q);Ri=inv(M.R);xb=M.f(x0,0);A0=M.A(x0,0);P=A0@P0@A0.T+M.Q;pr=(lambda v:np.clip(v,*box)) if box else (lambda v:v)
    est=np.zeros((K+1,2));pred=np.zeros((K+1,2));its=[];mis=[];x1=pr(xb)[None,:]
    def res(xi,k,L):return np.array([xi[0]-xb]+[xi[i+1]-M.f(xi[i],k+1-L+i) for i in range(L-1)]),np.array([Y[k+1-L+i]-M.h(xi[i],k+1-L+i) for i in range(L)])
    J=lambda e,v,Pi:e[0]@Pi@e[0]+np.einsum('ij,jk,ik',e[1:],Qi,e[1:])+Ri[0,0]*(v**2).sum()
    for k in range(1,K+1):
        L=min(k,l);Pi=inv(P);xi=x1.copy();pred[k]=xi[-1]
        for it in range(1,rho+1):
            e,v=res(xi,k,L);H=np.zeros((n*L,n*L));gr=np.zeros((L,n))
            for i in range(L):
                kk=k+1-L+i;W=Pi if i==0 else Qi;a=slice(n*i,n*i+n);H[a,a]+=W;gr[i]+=W@e[i];Ci=(M.H if gn else M.C)(xi[i],kk);H[a,a]+=Ci.T@Ri@Ci;gr[i]-=Ci.T@Ri@v[i]
                if i<L-1:
                    Ai=(M.F if gn else M.A)(xi[i],kk);b=slice(n*i+n,n*i+2*n);H[a,a]+=Ai.T@Qi@Ai;H[b,a]-=Qi@Ai;H[a,b]-=Ai.T@Qi;gr[i]-=Ai.T@Qi@e[i+1]
            gr=gr.ravel();x=xi.ravel();s=-solve(H,gr) if box is None else boxqp(H,H@x-gr,np.tile(box[0],L),np.tile(box[1],L),x)-x
            if ls:
                c0=J(e,v,Pi);t=1.;ok=False
                for _ in range(31):
                    if J(*res((x+t*s).reshape(L,n),k,L),Pi)<=c0+2e-4*t*gr@s:ok=True;break
                    t/=2
                s=s*t if ok else 0*s
            z=(x+s).reshape(L,n);dl=norm(s);xi=(x+phi*s).reshape(L,n)
            if dl<eps:break
        est[k]=z[-1];its.append(it);mis.append(dl>=eps);nx=pr(M.f(z[-1],k))
        if k>=l:P=ric(P,(M.F if jac else M.A)(z[0],k+1-l),(M.H if jac else M.C)(z[0],k+1-l),M.Q,M.R,qa);xb=z[1].copy();x1=np.vstack([z[1:],nx])
        else:x1=np.vstack([z,nx])
    return est,pred,np.array(its),np.array(mis)
def ekf(M,Y,x,P):
    K=len(Y)-1;est=np.zeros((K+1,2));pred=np.zeros((K+1,2))
    for k in range(1,K+1):
        F=M.F(x,k-1);x=M.f(x,k-1);P=F@P@F.T+M.Q;pred[k]=x;H=M.H(x,k);G=P@H.T@inv(H@P@H.T+M.R);x=x+G@(Y[k]-M.h(x,k));P=(np.eye(2)-G@H)@P;est[k]=x
    return est,pred
def table1():
    K=120
    def trec(E):
        b=np.where(~(np.abs(E[1:])<=2))[0];return f'{.05*(1 if len(b)==0 else b[-1]+2):.2f}' if len(b)==0 or b[-1]+1<K else '-'
    T={'tanh':{20:'.15/.20 .15/.20 .15/.20',40:'.35/.40 .35/.40 .35/.35',60:'.55/.60 .50/.50 .45/.45',80:'1.05/1.05 .60/.60 .50/.55',100:'1.85/1.90 .90/1.00 .60/.60',150:'5.60/5.65 2.75/2.95 .65/.85'},
       'clip':{20:'.10/.15 .10/.15 .10/.15',40:'-/- -/- .30/.35',60:'-/- -/- .40/.40',80:'-/- -/- .45/.50',100:'-/- -/- .50/.55',150:'-/- -/- .65/.80'}}
    ok=True;dif=0;swap=[]
    for s in T:
        M=Quad(s);X=np.zeros((K+1,2));X[0]=[10,0]
        for k in range(K):X[k+1]=M.f(X[k],k)
        Y=np.array([M.h(x,k) for k,x in enumerate(X)]);S=lambda r:trec(r[0][:,0]-X[:,0])+'/'+trec(r[1][:,0]-X[:,0])
        for z0,ref in T[s].items():
            x0=np.array([z0,0.]);I=np.eye(2)
            with np.errstate(all='ignore'):
                a=[S(ekf(M,Y,x0,I)),S(mhe(M,Y,x0,I,12,gn=True,jac=True,qa=1e-5)),S(mhe(M,Y,x0,I,12,qa=1e-5))];g=S(mhe(M,Y,x0,I,12,gn=True,jac=True,ls=True,qa=1e-5));o=S(mhe(M,Y,x0,I,12,rho=1,qa=1e-5))
                if z0==150 and s=='tanh':swap=[S(mhe(M,Y,x0,I,12,gn=True,ls=q,qa=1e-5)) for q in (False,True)]
            ok&=[v.replace('0.','.') if v[0]=='0' or '/0.' in v else v for v in a]==ref.split() and g==a[1];dif+=sum(p!=q for p,q in zip(o.split('/'),a[2].split('/')))
    check('Table 1, all 72 entries, with and without line search',ok);check('rho=1 changes two entries',dif==2);check('GN-MHE with (28) in (27) does not recover from 150 m',swap==['-/-','-/-'])
def mc():
    def sim(M,x0,K,g):
        c=np.linalg.cholesky(M.Q);X=np.zeros((K+1,2));X[0]=x0
        for k in range(K):X[k+1]=M.f(X[k],k)+c@g.standard_normal(2)
        return X,np.array([M.h(x,k)+np.sqrt(M.R[0])*g.standard_normal(1) for k,x in enumerate(X)])
    rm=lambda r,X,l:np.r_[[np.sqrt(((e[l:]-X[l:])**2).mean(0)) for e in r[:2]]].ravel()
    print('INFO NumPy draws, not the MATLAB stream: statistical comparison alone (RMSE: estimate 1, 2, predicted 1, 2)')
    g=np.random.default_rng(1000);M=Quad('tanh');a=[];b=[]
    for t in range(100):
        X,Y=sim(M,[10.,0],120,g);x0=np.array([100.,-20.]);a.append(rm(ekf(M,Y,x0,np.eye(2)),X,12));b.append(rm(mhe(M,Y,x0,np.eye(2),12,qa=1e-5),X,12))
    print('INFO Table 2  EKF',np.mean(a,0).round(2),'(paper 32.31 3.54 33.09 3.43)  iSCD-MHE',np.mean(b,0).round(2),'(paper 0.56 1.68 0.63 1.78)')
    g=np.random.default_rng(2000);M=Reac();bx=(np.zeros(2),10*np.ones(2));cs={'unconstrained 1':dict(),'constrained 1':dict(box=bx),'constrained 2/3':dict(box=bx,phi=2/3),'GN constrained':dict(box=bx,gn=True,jac=True),'constrained 2/3, Jacobian in (27)':dict(box=bx,phi=2/3,jac=True),'GN constrained, (28) in (27)':dict(box=bx,gn=True)};A={n:[] for n in cs};I={n:[] for n in cs};S={n:0 for n in cs};N={n:0 for n in cs}
    for t in range(100):
        X,Y=sim(M,[3.,1.],60,g)
        for n,o in cs.items():r=mhe(M,Y,np.array([.1,4.5]),36*np.eye(2),10,**o);A[n].append(rm(r,X,10));I[n].append(r[2]);S[n]+=r[3].sum();N[n]+=r[0][10:,0].min()<0
    pap={'unconstrained 1':'2.04 2.00 2.16 2.09, 11.17, 2320, 92','constrained 1':'0.066 0.085 0.069 0.090, 7.46, 1039, 0','constrained 2/3':'0.061 0.081 0.059 0.082, 11.16, 100, 0','GN constrained':'0.044 0.061, 3.26','constrained 2/3, Jacobian in (27)':'0.043 0.058, 10.97','GN constrained, (28) in (27)':'0.070 0.091, 3.80'}
    for n in cs:print(f'INFO Table 3  {n}:',np.mean(A[n],0).round(3),f'mean i* {np.mean(I[n]):.2f} misses {S[n]} trials with negative p_A {N[n]} (paper {pap[n]})')
def limits():
    """not in the paper: largest initial altitude estimates, and the two ways to count unfinished windows"""
    K=120
    for sens in('clip','tanh'):
        M=Quad(sens);X=np.zeros((K+1,2));X[0]=[10,0]
        for k in range(K):X[k+1]=M.f(X[k],k)
        Y=np.array([M.h(x,k) for k,x in enumerate(X)]);o=[]
        for z0 in(150,500,1000,1500,2000,2500,3000):
            e=np.abs(mhe(M,Y,np.array([z0,0.]),np.eye(2),12,qa=1e-5)[0][1:,0]-X[1:,0]);b=np.where(e>2)[0];o.append(f'{z0}: '+('none' if len(b) and b[-1]==K-1 else f'{(b[-1]+2)*.05:.2f} s')+f' (final error {e[-1]:.1f} m)')
        print('INFO Example 1 without disturbances,',sens,'- recovery time of iSCD-MHE for larger initial altitude estimates (m):',', '.join(o))
    # horizon and SCDC factorization. A+gamma*u*I and B-gamma*x give the same f, because gamma*u*x-gamma*x*u=0
    def run(sens,z0,l,g=0.):
        M=Quad(sens);X=np.zeros((K+1,2));X[0]=[10,0]
        for k in range(K):X[k+1]=M.f(X[k],k)
        Y=np.array([M.h(x,k) for k,x in enumerate(X)]);A0=M.A;M.A=lambda x,k:A0(x,k)+g*M.u(k)*np.eye(2)
        e=np.abs(mhe(M,Y,np.array([z0,0.]),np.eye(2),l,qa=1e-5)[0][1:,0]-X[1:,0]);b=np.where(e>2)[0];return ('none' if len(b) and b[-1]==K-1 else f'{(b[-1]+2)*.05:.2f} s')+f' (final error {e[-1]:.1f} m)'
    for sens in('clip','tanh'):
        print('INFO Example 1,',sens,'- horizon l, initial altitude estimate (m):',', '.join(f'{l}, {z}: {run(sens,z,l)}' for l,z in((2,150),(2,1000),(2,1500),(4,1500),(4,2000),(8,2000),(24,2000))))
        print('INFO Example 1,',sens,'- 150 m, l=12, factorization A+gamma*u*I, gamma:',', '.join(f'{g}: {run(sens,150,12,g)}' for g in(0.,-.02,-.05,-.1,.05)))
    g=np.random.default_rng(2000);c=np.linalg.cholesky(Reac().Q);E={0.:[],.05:[],-.05:[]};ms={q:0 for q in E}
    for t in range(100):
        R0=Reac();X=np.zeros((61,2));X[0]=[3,1]
        for k in range(60):X[k+1]=R0.f(X[k],k)+c@g.standard_normal(2)
        Y=np.array([R0.h(x,k)+np.sqrt(R0.R[0])*g.standard_normal(1) for k,x in enumerate(X)])
        for q in E:
            M=Reac();A0=M.A;M.A=lambda x,k,q=q,A0=A0:A0(x,k)+q*np.array([[x[1],-x[0]],[0,0]])
            r=mhe(M,Y,np.array([.1,4.5]),36*np.eye(2),10,box=(np.zeros(2),10*np.ones(2)),phi=2/3);E[q].append(np.sqrt(((r[0][10:]-X[10:])**2).mean(0)));ms[q]+=int(np.sum(r[3]))
    print('INFO Example 3, constrained, phi=2/3, factorization A+gamma*[p_B -p_A; 0 0], gamma: RMSE of p_A, p_B (atm), misses:',', '.join(f'{q}: {np.mean(E[q],0).round(3)}, {ms[q]}' for q in E))
    M=Quad('tanh');g=np.random.default_rng(1000);c=np.linalg.cholesky(M.Q);a=b=0
    for t in range(100):
        X=np.zeros((K+1,2));X[0]=[10,0]
        for k in range(K):X[k+1]=M.f(X[k],k)+c@g.standard_normal(2)
        Y=np.array([M.h(x,k)+np.sqrt(M.R[0])*g.standard_normal(1) for k,x in enumerate(X)]);r=mhe(M,Y,np.array([100.,-20.]),np.eye(2),12,qa=1e-5);a+=(np.array(r[2][:11])==15).sum();b+=np.sum(r[3][:11])
    print(f'INFO Example 1, growing windows of 100 trials: {a} terminate at i=rho (paper: 503), of which {b} are misses, that is, delta>=eps')
if __name__=='__main__':
    t=time.time();changed();small();ex2();table1()
    if 'all' in sys.argv[1:]:mc();limits()
    print(f'{sum(out)} of {len(out)} checks pass, {time.time()-t:.0f} s')

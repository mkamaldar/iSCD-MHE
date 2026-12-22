"""Interval-arithmetic check (mpmath, 50 digits) of the constants and bounds of Example 2 of the paper
and of the divergence of the tangent iterates of Fig. 1. Written from the text of the paper.
Usage: python3 example2_interval_check.py   (requires mpmath)
Equation numbers are those of the version of the paper of December 2026."""
from mpmath import iv, mp
iv.dps=50; mp.dps=50
I=iv.mpf; up=lambda z:mp.mpf(z.b); lo=lambda z:mp.mpf(z.a); S=lambda v,n=9:mp.nstr(v,n)
def _dir(v,n,f):                                   # v rounded up (f=mp.ceil) or down (f=mp.floor) to n significant digits
    q=mp.mpf(10)**(mp.floor(mp.log10(abs(v)))-n+1); return mp.nstr(f(v/q)*q,n)
Su=lambda v,n=9:_dir(v,n,mp.ceil); Sl=lambda v,n=9:_dir(v,n,mp.floor)   # printed upper bounds are rounded up, printed lower bounds are rounded down
ok=[]
def check(name,b,info=''): ok.append(bool(b)); print(('PASS ' if b else 'FAIL ')+name+' | '+info)
Ts=I('0.02'); mb=I('0.005'); vs=I('0.0005'); K=200; w=I('1e-5'); s=iv.sqrt(I(2))/2
# true trajectory, k = 1, ..., K+1
x=[I('0.15'),I('-0.10')]; hist={1:x}; sg={0:(-s,s),1:(s,s),2:(s,-s),3:(-s,-s)}; hm=mp.mpf(0)
for k in range(1,K+1):
    hm=max(hm,up(iv.sqrt(x[0]**2+x[1]**2))); c=sg[(k-1)%4]; uu=I('0.05')*iv.cos(I('0.5')*k*Ts)
    x=[x[0]+Ts*x[1]+w*c[0], x[1]+Ts*(mb*(1-x[0]**2)*x[1]-x[0]+uu)+w*c[1]]; hist[k+1]=x
last=up(iv.sqrt(x[0]**2+x[1]**2)); hm=max(hm,last)
check('||x_k|| < 0.181 for k <= K+1',hm<mp.mpf('0.181'),f'max <= {S(hm,12)}, ||x_(K+1)|| <= {S(last)}')
# Gramian along the true trajectory
t=I('8.00079e-4'); good=True
for k in range(3,K+1):
    Ph=[[I(1),I(0)],[I(0),I(1)]]; O=[[I(0),I(0)],[I(0),I(0)]]
    for j in range(-2,1):
        z=hist[k+j]; c1=1+vs*z[0]**2; row=[c1*Ph[0][0],c1*Ph[0][1]]
        for a in range(2):
            for b in range(2): O[a][b]+=row[a]*row[b]
        A=[[I(1),Ts],[-Ts,1+Ts*mb*(1-z[0]**2)]]; Ph=[[A[i][0]*Ph[0][m]+A[i][1]*Ph[1][m] for m in range(2)] for i in range(2)]
    good&=lo(O[0][0]-t)>0 and lo((O[0][0]-t)*(O[1][1]-t)-O[0][1]**2)>0
check('O_{k,3}(X_k) >= 8.00079e-4 I for all windows',good)
# constants (39), (40), (45), (50), (53), (55), (56)
xD=I('0.3'); ab=iv.sqrt(1+Ts**2)+Ts*mb; cb=1+vs*xD**2; LA=2*Ts*mb*xD; LC=2*vs*xD
Lo=iv.sqrt(LC**2+(ab*LC+cb*LA)**2+(ab**2*LC+2*ab*cb*LA)**2); a3=(iv.sqrt(t)-Lo*I('0.05'))**2
Lf=LA*I('0.25'); Lh=LC*I('0.25'); aN=ab**2; s3=1+ab**2; st=iv.sqrt(1+s3); mu=ab+Lf
gam=iv.sqrt(aN**2/a3+(cb*aN*st/iv.sqrt(a3)+iv.sqrt(s3))**2); J=2*Lf**2+3*Lh**2; th=gam*iv.sqrt(J)
fl=mu**2*gam**2/(1-mu**2*th**2); ce=lambda p:iv.sqrt(th**2+gam**2/I(p)); le=lambda p:mu*ce(p)
cp=ab**2*aN**2/a3; need=(fl-cp)/(1+s3)-1; db=mu*gam*iv.sqrt(2*w**2+3*w**2)/(1-th)+w
check('alpha_3 > 7.9829e-4',lo(a3)>mp.mpf('7.9829e-4'),'>= '+Sl(lo(a3),10))
check('gamma_3 < 72.07',up(gam)<mp.mpf('72.07'),'<= '+Su(up(gam),8))
check('mu_w theta_3 < 0.0095',up(mu*th)<mp.mpf('0.0095'),'<= '+Su(up(mu*th),6))
check('(55) holds for p >= 5.20e3',up(fl)<5200,'right-hand side <= '+Su(up(fl),8))
check('(55) and (56) imply q_a > 1.31e3',lo(need)>1310,'q_a > '+Sl(lo(need),8))
check('c_e, lambda_e < 0.0466 for p = 2.5e6',up(ce('2.5e6'))<mp.mpf('0.0466') and up(le('2.5e6'))<mp.mpf('0.0466'),f"c_e <= {Su(up(ce('2.5e6')),7)}, lambda_e <= {Su(up(le('2.5e6')),7)}")
check('1/(1+q_a) < 4e-7 for q_a = 2.5e6, which bounds ||P_1^{-1}|| and, with (29) and Q_k = I_2, ||P_{k+1-l}^{-1}|| for k >= l+1',up(1/(1+I('2.5e6')))<mp.mpf('4e-7'),'1/(1+q_a) <= '+Su(up(1/(1+I('2.5e6'))),10))
check('lambda_e < 0.721 for p = 1e4',up(le('1e4'))<mp.mpf('0.721'),'<= '+Su(up(le('1e4')),8))
check('p = q_a = 1e4: dbar < 0.0017 < 0.0139 < (1-lambda_e) r, dbar/(1-lambda_e) < r, and 1e4 exceeds the right-hand side of (55) and the bound 1.31e3 of (56)',up(db)<mp.mpf('0.0017') and lo((1-le('1e4'))*I('0.05'))>mp.mpf('0.0139') and up(db/(1-le('1e4')))<mp.mpf('0.05') and up(fl)<10000 and up((I('1e4')-cp)/(1+s3)-1)<10000,'(1-lambda_e) r >= '+Sl(lo((1-le('1e4'))*I('0.05')),6))
check('dbar < 0.0017 < 0.0476 < (1-lambda_e) r',up(db)<mp.mpf('0.0017') and lo((1-le('2.5e6'))*I('0.05'))>mp.mpf('0.0476'),'dbar <= '+Su(up(db),8))
el=I('0.02')*iv.sqrt(I(2)); check('U_k <= r for all k: initial error 0.02 sqrt(2) < r and dbar/(1-lambda_e) < r',up(el)<mp.mpf('0.05') and up(db/(1-le('2.5e6')))<mp.mpf('0.05'),f"{S(up(el),6)}, {S(up(db/(1-le('2.5e6'))),6)}")
check('alpha_3 > Jbar(L_f,L_h)',lo(a3)>up(J),'Jbar <= '+Su(up(J),5))
# Fig. 1: divergence of the tangent iterates x -> x+(y-h(x))/h'(x) from xi_0 = 45, with h(x) = 30 tanh(x/30), y = 30 tanh(1/3).
# With t = |x|/30, the factor is N(x)/x = 1-(sinh(2t)/(2t))(1-y/h(x)), and u -> sinh(u)/u is increasing on (0,oo).
# For |x| >= 60: sinh(2t)/(2t) >= sinh(4)/4, 1-y/h(x) >= 1-tanh(1/3)/tanh(2) for x > 0, and 1-y/h(x) > 1 for x < 0.
E=iv.exp; sh=lambda z:(E(z)-E(-z))/2; ch=lambda z:(E(z)+E(-z))/2; tn=lambda z:sh(z)/ch(z)
c0=tn(I(1)/3); X=I(45); its=[]
for _ in range(2): X=X+30*(c0-tn(X/30))*ch(X/30)**2; its.append(X)
fac=1-sh(I(4))/4*(1-c0/tn(I(2)))
check('Fig. 1: first two tangent iterates are -51.9 and 268.0 after rounding',all(abs(up(a)-b)<mp.mpf('0.05') and abs(lo(a)-b)<mp.mpf('0.05') for a,b in zip(its,(mp.mpf('-51.9'),mp.mpf('268.0')))),f'{S(lo(its[0]),8)}, {S(lo(its[1]),8)}')
check('Fig. 1: factor < -3 for |x| >= 60, and the second iterate exceeds 60, thus the tangent iterates diverge',up(fac)<-3 and up(1-sh(I(4))/4)<-3 and lo(its[1])>60,'factor <= '+Su(up(fac),5))
print(f'{sum(ok)} of {len(ok)} checks pass')

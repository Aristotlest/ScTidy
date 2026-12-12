"""Bounded research candidate; no foreign BLAS, no dimension-specific direction rules.
Reproduce observed short-vector dot rounding in R's SkylakeX build, then use
installed SciPy LAPACK for reflectors, MRRR and orthogonal backtransform.
Not a general DSYEVR implementation; restricted to diagnostic n <= 30.
"""
from fractions import Fraction
import numpy as np
from scipy.linalg.lapack import dlarfg,dstemr,dormqr

def fma(x,y,z):
    return float(Fraction(float(x))*Fraction(float(y))+Fraction(float(z)))

def short_dot(x,y):
    n=len(x)
    if n>30:raise ValueError('Bounded research kernel supports at most 30')
    i=0; s=0.
    if n>=16:
        lane=[0.]*4
        for j in range(4):
            for q in range(4):lane[j]+=float(x[j+4*q])*float(y[j+4*q])
        s=(lane[0]+lane[2])+(lane[1]+lane[3]);i=16
    # Observed compiler vectorized remainder: products rounded separately,
    # additions follow input order. Last 0..3 entries use fused accumulation.
    end=i+((n-i)//4)*4
    while i<end:
        s=s+float(x[i])*float(y[i]);i+=1
    while i<n:
        s=fma(x[i],y[i],s);i+=1
    return s

def reduction(a,dot=short_dot):
    a=np.array(a,dtype=float,order='F');n=len(a);d=np.zeros(n);e=np.zeros(n);tau=np.zeros(n-1)
    for i in range(n-1):
        alpha,tail,t=dlarfg(n-i-1,a[i+1,i],a[i+2:,i].copy())
        v=np.r_[1.,tail];e[i]=alpha;tau[i]=t
        if t!=0:
            A=np.array(a[i+1:,i+1:],order='F')
            y=short_symv(t,A,v,lower=1)
            w=daxpy(v,y,a=-.5*t*dot(y,v))
            a[i+1:,i+1:]=dsyr2(-1,v,w,a=A,lower=1)
        a[i+1:,i]=np.r_[alpha,tail];d[i]=a[i,i]
    d[-1]=a[-1,-1]
    return d,e,tau,a

def eigen(a):
    a=np.asarray(a,dtype=float)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not 3<=len(a)<=30 or not np.isfinite(a).all():
        raise ValueError('Research eigen input must be a finite square matrix, 3<=n<=30')
    if not np.array_equal(a,a.T):raise ValueError('Research eigen input must be symmetric')
    d,e,tau,A=reduction(a)
    m,w,z,info=dstemr(d,e,0,0.,0.,0,0)
    if info or m!=len(a):raise RuntimeError((m,info))
    reflectors=np.array(A[1:,:-1],order='F')
    query=dormqr(b'L',b'N',reflectors,tau,np.array(z[1:],order='F'),-1)
    transformed,_,info=dormqr(b'L',b'N',reflectors,tau,np.array(z[1:],order='F'),int(query[1][0]))
    if info:raise RuntimeError(info)
    z[1:]=transformed
    return w,z


def short_symv(alpha, a, x, lower=1):
    """Research translation of pinned OpenBLAS SkylakeX lower unit-stride graph.

    Source and BSD notices: run-20261111-contract/source/v0.3.33-dsymv_L*.c.
    Scalar contractions follow the installed R binary, not reference BLAS.
    """
    n=len(x)
    if not lower or n>30:raise ValueError('lower, n<=30 required')
    a=np.asarray(a); x=[float(v) for v in x]; alpha=float(alpha)
    y=[0.]*n
    for j in range(0,n//4*4,4):
        t=[alpha*x[j+c] for c in range(4)]; s=[0.]*4
        for c in range(4):y[j+c]=fma(t[c],a[j+c,j+c],y[j+c])
        for c in range(3):
            start=j+c+1; end=j+4
            for i in range(start,end):y[i]=fma(t[c],a[i,j+c],y[i])
            # Compiler emits paired rounded products, with a scalar FMA tail.
            stop=start+(end-start)//2*2
            for i in range(start,stop):s[c]+=float(a[i,j+c])*x[i]
            for i in range(stop,end):s[c]=fma(a[i,j+c],x[i],s[c])
        start=j+4
        if n-(j+1)>=12:
            end=n//4*4; width=8; acc=[[0.]*8 for _ in range(4)]
            stop=start+(end-start)//8*8
            for i in range(start,stop):
                v=float(t[1]*a[i,j+1])
                for c in [0,2,3]:v=fma(t[c],a[i,j+c],v)
                y[i]+=v
                for c in range(4):acc[c][(i-start)%8]=fma(x[i],a[i,j+c],acc[c][(i-start)%8])
            folded=[[z[q]+z[q+4] for q in range(4)] for z in acc]
            for i in range(stop,end):
                v=float(t[1]*a[i,j+1])
                for c in [0,2,3]:v=fma(t[c],a[i,j+c],v)
                y[i]+=v
                for c in range(4):folded[c][(i-stop)%4]=fma(x[i],a[i,j+c],folded[c][(i-stop)%4])
            for c,z in enumerate(folded):s[c]+=(z[0]+z[2])+(z[1]+z[3])
            start=end
        # Compiler vectorizes rows but accumulates each column in input order.
        end=start+(n-start)//4*4
        for i in range(start,n):
            for c in range(4):
                y[i]=fma(t[c],a[i,j+c],y[i])
                if i<end:s[c]+=float(a[i,j+c])*x[i]
                else:s[c]=fma(a[i,j+c],x[i],s[c])
        for c in range(4):y[j+c]=fma(alpha,s[c],y[j+c])
    for j in range(n//4*4,n):
        t=alpha*x[j]; y[j]=fma(t,a[j,j],y[j]); s=0.
        start=j+1;end=start+(n-start)//4*4
        for i in range(start,n):
            y[i]=fma(t,a[i,j],y[i])
            if i<end:s+=float(a[i,j])*x[i]
            else:s=fma(a[i,j],x[i],s)
        y[j]=fma(alpha,s,y[j])
    return np.array(y)


def daxpy(x,y,a=1.):
    """Unit-stride bounded DAXPY: one binary64 FMA per element."""
    if a==0:return np.array(y,dtype=float,copy=True)
    return np.array([fma(a,xi,yi) for xi,yi in zip(x,y)])


def dsyr2(alpha,x,y,a,lower=1):
    """Lower DSYR2 follows two ordered AXPY calls per column."""
    if not lower:raise ValueError('lower triangle required')
    result=np.array(a,dtype=float,order='F',copy=True)
    for j in range(len(x)):
        # Actual OpenBLAS syr2_L first updates with alpha*x[j] times y,
        # then alpha*y[j] times x. Zero coefficients are quick returns.
        first=float(alpha)*float(x[j]);second=float(alpha)*float(y[j])
        for i in range(j,len(x)):
            if first!=0:result[i,j]=fma(first,y[i],result[i,j])
            if second!=0:result[i,j]=fma(second,x[i],result[i,j])
    return result


from sctidy._r.gam_cs import CardinalCS as _ProductionCardinalCS
from scipy.interpolate import CubicSpline
from scipy.linalg.lapack import dptsv

class ResearchCardinalCS(_ProductionCardinalCS):
    """Unpublished candidate: preserve R one-based type-7 index rounding."""
    def __init__(self, x, k=10):
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 3:
            raise ValueError('k must be an integer >= 3')
        unique = np.unique(np.asarray(x, dtype=float))
        if not np.isfinite(unique).all() or len(unique) < k:
            raise ValueError('Need finite x and at least k unique values')
        # R type-7 quantile arithmetic (not NumPy's alternative interpolation order).
        positions = 1 + (len(unique)-1) * np.linspace(0, 1, k)
        lo = np.floor(positions).astype(int)
        hi = np.ceil(positions).astype(int)
        weight = positions-lo
        self.knots = (1-weight)*unique[lo-1] + weight*unique[hi-1]
        self.spline = CubicSpline(self.knots, np.eye(k), bc_type='natural')
        # D' B^-1 D, with the same operation order as mgcv getFS.
        # Tiny rounding changes rotate the two zero eigenvectors before cs shrinkage.
        h = np.diff(self.knots)
        D = np.zeros((k-2, k), order='F')
        for j in range(k-2):
            D[j,j] = 1/h[j]
            D[j,j+2] = 1/h[j+1]
            D[j,j+1] = -D[j,j]-D[j,j+2]
        if k == 3:
            B, info = D / ((h[0]+h[1])/3), 0
        else:
            _, _, B, info = dptsv((h[:-1]+h[1:])/3, h[1:-1]/6, D)
        if info != 0:
            raise ValueError('Curvature solve failed')
        S = np.empty((k,k))
        S[0] = B[0]*(1/h[0])
        if k > 3:
            S[1] = B[0]*(-1/h[0]-1/h[1])+B[1]*(1/h[1])
            for j in range(2,k-2):
                a,c = 1/h[j-1],1/h[j]
                b = -a-c
                S[j] = (B[j-2]*a+B[j-1]*b)+B[j]*c
            j = k-2
            S[j] = B[j-2]*(1/h[j-1])+B[j-1]*(-1/h[j-1]-1/h[j])
        else:
            S[1] = B[0]*(-1/h[0]-1/h[1])
        S[k-1] = B[k-3]*(1/h[k-2])
        self.curvature = (S + S.T) / 2
        eig, U = eigen(self.curvature)
        eig[1] = .1 * eig[2]
        eig[0] = .1 * eig[1]
        self.penalty = (U * eig) @ U.T



def fit_cs_research(x,y,*,k=10):
    """Unpublished k=3..30 Gaussian cs fit with the verified arithmetic graph."""
    from sctidy._r.gam_cs import GaussianCSREML
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if x.ndim!=1 or y.ndim!=1 or x.shape!=y.shape or not len(x):
        raise ValueError('x and y must be nonempty aligned one-dimensional arrays')
    if isinstance(k,(bool,np.bool_)) or not isinstance(k,(int,np.integer)) or not 3<=k<=30:
        raise ValueError('Research k must be an integer between 3 and 30')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('x and y must be finite')
    if np.ptp(y)==0:raise ValueError('Constant response has undefined Gaussian REML scale')
    cs=ResearchCardinalCS(x,k)
    cs.penalty_scale=np.linalg.norm(cs.penalty,1)/np.linalg.norm(cs.basis(x),np.inf)**2
    return cs,GaussianCSREML(cs,x,y)

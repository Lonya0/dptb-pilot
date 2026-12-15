"""Boundary-preserving Schur realization and ideal-BCS-reservoir scattering.

The energy-dependent middle is a positive-metric low-energy approximation.
Bulk normal lead embedding is frozen at EF (wide-band/Andreev boundary).
High-Q interior states are eliminated by Schur complement, never clipped.
"""
import os,sys
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[name]='1'
import numpy as np
from .basis import RY, herm
from .linalg import matmul as mm
from .green import lead_surface

def adj(x):return x.conj().T

def reduce_pencil(q,s,dl,dr,cutoff=1.):
    n=len(q);bd=np.r_[np.arange(dl),np.arange(n-dr,n)];mid=np.arange(dl,n-dr)
    ev,uv=np.linalg.eigh(herm(q[np.ix_(mid,mid)]))
    low=abs(ev)<cutoff;lo,hi=uv[:,low],uv[:,~low]
    # Embedding of kept boundary/low-Q variables, including all virtual high-Q states.
    bq=q[np.ix_(mid,bd)]
    trans=np.zeros((n,len(bd)+lo.shape[1]),complex)
    trans[bd,np.arange(len(bd))]=1
    correction=-mm(hi,mm(adj(hi),bq)/ev[~low,None])
    trans[np.ix_(mid,np.arange(len(bd)))]=correction
    trans[np.ix_(mid,np.arange(len(bd),trans.shape[1]))]=lo
    h=herm(mm(adj(trans),mm(q,trans)))
    metric=herm(mm(adj(trans),mm(s,trans)))
    eig=np.linalg.eigvalsh(metric)
    if eig[0]<=1e-10:raise ValueError(f'Nonpositive Schur metric: {eig[0]:.12g}')
    return h,metric,trans,dict(full_dimension=n,retained_dimension=len(h),
        interior_retained=int(sum(low)),interior_eliminated=int(sum(~low)),
        high_Q_min_abs=float(min(abs(ev[~low]))) if (~low).any() else None,metric_min=float(eig[0]),
        metric_max=float(eig[-1]),cutoff_Q=cutoff,no_clipping=True)

def normal_selfenergy(lead,side,energy=0.,eta=1e-10):
    # Q=H-E S. Existing density matrices already equal -dQ/dE.
    z=energy+1j*eta
    surface,steps=lead_surface(z,lead.k0,lead.density0,
                              lead.kp,lead.densityp,side)
    hp,sp=(lead.kp,lead.densityp) if side=='right' else (adj(lead.kp),adj(lead.densityp))
    sig=mm(mm(hp-z*sp,surface),adj(hp)-z*adj(sp))
    return sig,steps

def reservoir(lead,side,eta=1e-10,with_derivative=True,expected_rank=None):
    sig,steps=normal_selfenergy(lead,side,eta=eta)
    lamb=herm(sig);gam=herm(1j*(sig-adj(sig)))
    ev,v=np.linalg.eigh(gam)
    # The physical propagating rank is separated from eta-induced closed-channel tails.
    active=ev>1e-6*max(1.,float(ev[-1]))
    if expected_rank is not None:
        active=np.arange(len(ev))>=len(ev)-expected_rank
    if ev[0]<-1e-8:raise ValueError('Noncausal normal electrode self energy')
    w=v[:,active]*np.sqrt(ev[active])[None,:]
    step=.00018/RY
    sm,_=normal_selfenergy(lead,side,energy=-step,eta=eta)
    sp,_=normal_selfenergy(lead,side,energy=step,eta=eta)
    derivative=herm((sp-sm)/(2*step)) if with_derivative else np.zeros_like(lamb)
    # Only the gapped (zero spectral-density) reservoir sector admits a local,
    # Hermitian, passive energy expansion. The continuum must remain a bath.
    closed=np.eye(len(gam))-mm(v[:,active],adj(v[:,active]))
    derivative=herm(mm(mm(closed,derivative),closed))
    de=np.linalg.eigvalsh(derivative)
    # Energy-dependent nonorthogonal contacts contribute to this derivative;
    # acceptance is positive definiteness of the complete device metric below.
    curvature=herm((sp+sm-2*sig)/(2*step**2))
    cv,cu=np.linalg.eigh(-derivative)
    selected=cv>1.
    c=cv[selected];u=cu[:,selected]
    aux=np.empty((len(ev),0),complex);poles=np.empty(0)
    if len(c):
        b=mm(mm(adj(u),curvature),u)/np.sqrt(c[:,None]*c[None,:])
        vals,vec=np.linalg.eigh(herm(-b))
        finite=abs(vals)>10. # Pole energies within 0.1 Ry; remote parts stay linear.
        poles=1/vals[finite]
        aux=mm(u*np.sqrt(c)[None,:],vec[:,finite])
    rest=derivative+mm(aux,adj(aux))
    return lamb,w,(rest,aux,poles),dict(rank=int(sum(active)),gamma_min=float(ev[0]),
        gamma_max=float(ev[-1]),discarded_gamma_norm=float(max(ev[~active],default=0)),
        eta_Ry=eta,decimation_steps=steps,
        lambda_derivative_norm=float(np.linalg.norm(derivative,2)),
        closed_derivative_max=float(de[-1]),
        auxiliary_poles_Ry=poles.tolist(),auxiliary_rank=len(poles),
        gamma_relative_window_change=float(np.linalg.norm(1j*((sp-sm)-adj(sp-sm)),2)/max(ev[-1],1e-30)))

def realize(h,s,dl,dr,left,right,expected_ranks=None,response_scale=1.):
    l0,wl,ldata,lmeta=reservoir(left,'left',expected_rank=None if expected_ranks is None else expected_ranks[0])
    r0,wr,rdata,rmeta=reservoir(right,'right',expected_rank=None if expected_ranks is None else expected_ranks[1])
    ld,la,lp=ldata;rd,ra,rp=rdata
    ld=ld*response_scale;rd=rd*response_scale
    la=la*np.sqrt(response_scale);ra=ra*np.sqrt(response_scale)
    hh=h.copy();hh[:dl,:dl]+=l0;hh[dl:dl+dr,dl:dl+dr]+=r0
    w=np.zeros((len(h),wl.shape[1]+wr.shape[1]),complex)
    w[:dl,:wl.shape[1]]=wl;w[dl:dl+dr,wl.shape[1]:]=wr
    metric=s.copy();metric[:dl,:dl]-=ld;metric[dl:dl+dr,dl:dl+dr]-=rd
    n=len(hh);extra=len(lp)+len(rp)
    extended_h=np.zeros((n+extra,n+extra),complex);extended_s=np.eye(n+extra,dtype=complex)
    extended_h[:n,:n]=hh;extended_s[:n,:n]=metric
    offset=n
    for block,aa,pp in [(slice(0,dl),la,lp),(slice(dl,dl+dr),ra,rp)]:
        hopping=aa*pp[None,:]
        extended_h[block,block]+=mm(hopping,adj(aa))
        extended_h[block,offset:offset+len(pp)]=hopping
        extended_h[offset:offset+len(pp),block]=adj(hopping)
        extended_h[offset:offset+len(pp),offset:offset+len(pp)]=np.diag(pp)
        offset+=len(pp)
    hh=extended_h;w=np.pad(w,((0,extra),(0,0)))
    chol=np.linalg.cholesky(extended_s)
    a=np.linalg.solve(chol,hh)
    a=herm(np.linalg.solve(chol,a.conj().T).conj().T)
    en,vec=np.linalg.eigh(a)
    coupling=mm(adj(vec),np.linalg.solve(chol,w))
    return en,coupling,wl.shape[1],dict(left=lmeta,right=rmeta)

def scattering(energy,en,coupling):
    # en and energy in Ry; coupling contains sqrt(Gamma_Ry).
    if np.min(abs(energy-en))<1e-14:
        direct=np.diag(energy-en)+.5j*mm(coupling,adj(coupling))
        return np.eye(coupling.shape[1])-1j*mm(adj(coupling),np.linalg.solve(direct,coupling))
    g=mm(adj(coupling),coupling/(energy-en[:,None]))
    ident=np.eye(g.shape[0],dtype=complex)
    return np.linalg.solve((ident+.5j*g).T,(ident-.5j*g).T).T

def transmission(s,nleft):return float(np.sum(abs(s[nleft:,:nleft])**2))

def realize_constant_boundary(h,s,dl,dr,left,right,expected_ranks=None):
    """Keep explicit bulk cells; freeze only the remote absorbing boundary."""
    hh=h.copy();ws=[];reports=[]
    for side,lead,block,rank in [
        ('left',left,slice(0,dl),None if expected_ranks is None else expected_ranks[0]),
        ('right',right,slice(dl,dl+dr),None if expected_ranks is None else expected_ranks[1])]:
        sig,steps=normal_selfenergy(lead,side)
        gam=herm(1j*(sig-adj(sig)));ev,vec=np.linalg.eigh(gam)
        active=ev>1e-6*max(1.,ev[-1]) if rank is None else np.arange(len(ev))>=len(ev)-rank
        ww=vec[:,active]*np.sqrt(ev[active])[None,:]
        hh[block,block]+=herm(sig);ws.append(ww)
        reports.append(dict(rank=int(sum(active)),gamma_max=float(ev[-1]),remote_boundary_eta_Ry=1e-10))
    w=np.zeros((len(hh),sum(x.shape[1] for x in ws)),complex)
    w[:dl,:ws[0].shape[1]]=ws[0];w[dl:dl+dr,ws[0].shape[1]:]=ws[1]
    chol=np.linalg.cholesky(s);a=np.linalg.solve(chol,hh)
    a=herm(np.linalg.solve(chol,a.conj().T).conj().T)
    en,vec=np.linalg.eigh(a);coupling=mm(adj(vec),np.linalg.solve(chol,w))
    return en,coupling,ws[0].shape[1],dict(left=reports[0],right=reports[1])

def integrand(s,nleft,a2,phases):
    sh=adj(s);m=len(s);d0=mm(sh,s)
    plus=np.zeros_like(s);minus=np.zeros_like(s)
    plus[:nleft]=mm(sh[:nleft,nleft:],s[nleft:])
    minus[nleft:]=mm(sh[nleft:,:nleft],s[:nleft])
    # P^dagger S^dagger P S; off-diagonal lead terms carry e^(+/-i phi).
    u=d0[None]+np.expm1(1j*phases)[:,None,None]*plus+np.expm1(-1j*phases)[:,None,None]*minus
    du=(1j*np.exp(1j*phases)[:,None,None]*plus-1j*np.exp(-1j*phases)[:,None,None]*minus)
    k=np.eye(m)[None]+a2*u
    val=np.linalg.solve(k,a2*du)
    return np.trace(val,axis1=-2,axis2=-1).real

def current(en,coupling,nleft,phases,gap_eV=.00018,order=32,frozen=False):
    """Return hbar I/(e Delta), spin degeneracy included once.

    omega=Delta*tan(theta) integrates the entire positive Matsubara axis.
    Determinant derivative includes both bound and continuum contributions.
    """
    phases=np.asarray(phases);gap=gap_eV/RY
    # Split low frequencies to resolve narrow resonances before mapping the tail.
    nodes,weights=np.polynomial.legendre.leggauss(order)
    edges=np.array([0,.01,.1,1,10,100])*gap
    frequencies=[];quadrature=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        frequencies.extend((nodes+1)*(hi-lo)/2+lo)
        quadrature.extend(weights*(hi-lo)/2)
    t=(nodes+1)/2
    frequencies.extend(edges[-1]/(1-t));quadrature.extend(weights*edges[-1]/(2*(1-t)**2))
    total=np.zeros_like(phases,dtype=float)
    s0=scattering(0.,en,coupling) if frozen else None
    for om,weight in zip(frequencies,quadrature):
        a=gap/(om+np.hypot(om,gap))
        scat=s0 if frozen else scattering(1j*om,en,coupling)
        total+=weight*integrand(scat,nleft,a*a,phases)
    return -2*total/(np.pi*gap)

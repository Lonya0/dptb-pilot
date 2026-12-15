"""BCS semi-infinite electrode embedding of the positive low-energy H/S.

Normal electrode H/S remains energy-dependent in the resolvent; no frozen
Gamma, channel-count approximation, or fitted electrode response is used.
Pairing matrix: Hermitian midpoint representation (Delta S + S Delta)/2,
with rigid bulk gap in external electrodes and zero gap in the device.
"""
import os,sys
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[name]='1'
import numpy as np
from .basis import RY, herm
from .causal_low_energy import mm, adj
from .green import lead_surface
LOW_RANK_STATS={}

def electrode_sigma(omega,gap,lead,side,pair_contact=.5):
    """Matsubara self energy; omega and gap have Ry units."""
    z=1j*omega;scale=np.hypot(omega,gap)
    h,s=(lead.kp,lead.densityp) if side=='right' else (adj(lead.kp),adj(lead.densityp))
    total=np.zeros((2*len(h),2*len(h)),complex)
    sectors=lead.sectors if hasattr(lead,'sectors') else [(np.eye(len(h)),lead)]
    for u,small in sectors:
        gp,_=lead_surface(1j*scale,small.k0,small.density0,small.kp,small.densityp,side)
        gm=adj(gp)
        ee=.5*((1+omega/scale)*gp+(1-omega/scale)*gm)
        hh=-.5*((1-omega/scale)*gp+(1+omega/scale)*gm)
        anomalous=gap/(2j*scale)*(gp-gm)
        gs=np.block([[ee,anomalous],[anomalous,hh]])
        hh_contact,ss_contact=mm(h,u),mm(s,u)
        forward=np.block([[z*ss_contact-hh_contact,-pair_contact*gap*ss_contact],
                          [-pair_contact*gap*ss_contact,z*ss_contact+hh_contact]])
        reverse=np.block([[z*adj(ss_contact)-adj(hh_contact),-pair_contact*gap*adj(ss_contact)],
                          [-pair_contact*gap*adj(ss_contact),z*adj(ss_contact)+adj(hh_contact)]])
        total+=mm(mm(forward,gs),reverse)
    return total

def high_frequency_metric(s,left,right):
    metric=s.copy();dl,dr=len(left.k0),len(right.k0)
    for lead,side,sl in [(left,'left',slice(0,dl)),(right,'right',slice(dl,dl+dr))]:
        gl,_=lead_surface(1j*1e5,lead.k0,lead.density0,lead.kp,lead.densityp,side)
        m=herm(1j*1e5*gl)
        contact=lead.densityp if side=='right' else adj(lead.densityp)
        metric[sl,sl]-=mm(mm(contact,m),adj(contact))
    eigen=np.linalg.eigvalsh(herm(metric))
    if eigen[0]<=0:raise ValueError('Nonpositive open high-frequency metric')
    return float(eigen[0])

def integrand(h,s,left,right,omega,gap,phases,pair_contact=.5):
    n=len(h);dl,dr=len(left.k0),len(right.k0)
    il=np.r_[np.arange(dl),np.arange(n,n+dl)]
    ir=np.r_[np.arange(dl,dl+dr),np.arange(n+dl,n+dl+dr)]
    a=np.zeros((2*n,2*n),complex)
    a[:n,:n]=1j*omega*s-h;a[n:,n:]=1j*omega*s+h
    sl=electrode_sigma(omega,gap,left,'left',pair_contact)
    sr=electrode_sigma(omega,gap,right,'right',pair_contact)
    a[np.ix_(il,il)]-=sl
    selector=np.zeros((2*n,len(ir)),complex);selector[ir,np.arange(len(ir))]=1
    result=[]
    for phi in phases:
        mat=a.copy();sigma=sr.copy()
        sigma[:dr,dr:]*=np.exp(1j*phi);sigma[dr:,:dr]*=np.exp(-1j*phi)
        mat[np.ix_(ir,ir)]-=sigma
        invright=np.linalg.solve(mat,selector)[ir]
        derivative=np.zeros_like(sr)
        derivative[:dr,dr:]=-1j*sigma[:dr,dr:]
        derivative[dr:,:dr]=1j*sigma[dr:,:dr]
        result.append(float(np.trace(mm(invright,derivative)).real))
    return np.array(result)

def current(h,s,left,right,phases,order=8,gap_eV=.00018,pair_contact=.5):
    phases=np.asarray(phases);gap=gap_eV/RY
    nodes,weights=np.polynomial.legendre.leggauss(order)
    edges=np.array([0,.01,.1,1,10,100])*gap
    freq=[];quad=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        freq.extend((nodes+1)*(hi-lo)/2+lo);quad.extend(weights*(hi-lo)/2)
    t=(nodes+1)/2;freq.extend(edges[-1]/(1-t));quad.extend(weights*edges[-1]/(2*(1-t)**2))
    value=np.zeros(len(phases))
    for omega,weight in zip(freq,quad):
        value+=weight*integrand(h,s,left,right,omega,gap,phases,pair_contact)
    return -2*value/(np.pi*gap)

def current_derivatives_integrand(h,s,left,right,omega,gap,pair_contact=.5):
    """I, dI/dphi and d2I/dphi2 at pi/2 from one inverse.

    Logdet derivatives are evaluated analytically, without phase differences.
    """
    n=len(h);dl,dr=len(left.k0),len(right.k0)
    il=np.r_[np.arange(dl),np.arange(n,n+dl)]
    ir=np.r_[np.arange(dl,dl+dr),np.arange(n+dl,n+dl+dr)]
    mat=np.zeros((2*n,2*n),complex)
    mat[:n,:n]=1j*omega*s-h;mat[n:,n:]=1j*omega*s+h
    sl=electrode_sigma(omega,gap,left,'left',pair_contact)
    sr=electrode_sigma(omega,gap,right,'right',pair_contact)
    sr[:dr,dr:]*=1j;sr[dr:,:dr]*=-1j
    mat[np.ix_(il,il)]-=sl;mat[np.ix_(ir,ir)]-=sr
    selector=np.zeros((2*n,len(ir)),complex);selector[ir,np.arange(len(ir))]=1
    g=np.linalg.solve(mat,selector)[ir]
    d1=np.zeros_like(sr);d2=np.zeros_like(sr)
    d1[:dr,dr:]=-1j*sr[:dr,dr:];d1[dr:,:dr]=1j*sr[dr:,:dr]
    d2[:dr,dr:]=sr[:dr,dr:];d2[dr:,:dr]=sr[dr:,:dr]
    a=mm(g,d1);b=mm(g,d2);a2=mm(a,a)
    c1=np.trace(a)
    first=np.trace(b)-np.trace(a2)
    second=-c1-3*np.trace(mm(a,b))+2*np.trace(mm(a2,a))
    return np.array([c1.real,first.real,second.real])

def current_derivatives_integrand_block(h,s,left,right,omega,gap,pair_contact=.5):
    """Exact Schur determinant; removes phase-independent device/lead factors."""
    dl,dr=len(left.k0),len(right.k0);nb=dl+dr
    qe=1j*omega*s-h
    if len(h)>nb:
        qe=qe[:nb,:nb]-mm(qe[:nb,nb:],np.linalg.solve(qe[nb:,nb:],qe[nb:,:nb]))
    qh=-adj(qe)
    kl=np.block([[qe[:dl,:dl],np.zeros((dl,dl))],[np.zeros((dl,dl)),qh[:dl,:dl]]])
    kr=np.block([[qe[dl:,dl:],np.zeros((dr,dr))],[np.zeros((dr,dr)),qh[dl:,dl:]]])
    x=np.block([[qe[:dl,dl:],np.zeros((dl,dr))],[np.zeros((dl,dr)),qh[:dl,dl:]]])
    y=np.block([[qe[dl:,:dl],np.zeros((dr,dl))],[np.zeros((dr,dl)),qh[dl:,:dl]]])
    kl-=electrode_sigma(omega,gap,left,'left',pair_contact)
    kr-=electrode_sigma(omega,gap,right,'right',pair_contact)
    transfer=mm(y,np.linalg.solve(kl,x))
    transfer[:dr,dr:]*=-1j;transfer[dr:,:dr]*=1j
    b1=np.zeros_like(transfer);b2=np.zeros_like(transfer)
    b1[:dr,dr:]=-1j*transfer[:dr,dr:];b1[dr:,:dr]=1j*transfer[dr:,:dr]
    b2[:dr,dr:]=-transfer[:dr,dr:];b2[dr:,:dr]=-transfer[dr:,:dr]
    gr=np.linalg.solve(kr,np.eye(2*dr))
    determinant=np.eye(2*dr)-mm(gr,transfer)
    rhs=np.concatenate([-mm(gr,b1),-mm(gr,b2)],axis=1)
    solved=np.linalg.solve(determinant,rhs);a,b=np.split(solved,2,axis=1)
    a2=mm(a,a);c1=np.trace(a)
    first=np.trace(b)-np.trace(a2)
    second=-c1-3*np.trace(mm(a,b))+2*np.trace(mm(a2,a))
    return np.array([c1.real,first.real,second.real])

def current_derivatives_integrand_lowrank(h,s,left,right,omega,gap,pair_contact=.5,relative_tolerance=1e-14):
    """Schur/Woodbury evaluation of the numerically low-rank pair transfer.

    This compresses off-diagonal transfer matrices at near machine precision;
    no overlap eigenvalue or physical electrode channel is deleted.
    """
    dl,dr=len(left.k0),len(right.k0);nb=dl+dr
    qe=1j*omega*s-h
    if len(h)>nb:qe=qe[:nb,:nb]-mm(qe[:nb,nb:],np.linalg.solve(qe[nb:,nb:],qe[nb:,:nb]))
    qh=-adj(qe)
    kl=np.block([[qe[:dl,:dl],np.zeros((dl,dl))],[np.zeros((dl,dl)),qh[:dl,:dl]]])
    kr=np.block([[qe[dl:,dl:],np.zeros((dr,dr))],[np.zeros((dr,dr)),qh[dl:,dl:]]])
    kl-=electrode_sigma(omega,gap,left,'left',pair_contact)
    kr-=electrode_sigma(omega,gap,right,'right',pair_contact)
    gl=np.linalg.solve(kl,np.eye(2*dl))
    ee=mm(mm(qe[dl:,:dl],gl[:dl,:dl]),qe[:dl,dl:])
    eh=mm(mm(qe[dl:,:dl],gl[:dl,dl:]),qh[:dl,dl:])
    he=mm(mm(qh[dl:,:dl],gl[dl:,:dl]),qe[:dl,dl:])
    hh=mm(mm(qh[dl:,:dl],gl[dl:,dl:]),qh[:dl,dl:])
    kr[:dr,:dr]-=ee;kr[dr:,dr:]-=hh
    factors=[];max_discarded=0.;ranks=[]
    for cross in [eh,he]:
        u,sv,vh=np.linalg.svd(cross,full_matrices=False)
        keep=sv>relative_tolerance*sv[0]
        max_discarded=max(max_discarded,float(max(sv[~keep],default=0)))
        factors.append((u[:,keep]*sv[keep][None,:],vh[keep]));ranks.append(int(sum(keep)))
    re,rh=ranks;rank=re+rh
    ff=np.zeros((2*dr,rank),complex);rr=np.zeros((rank,2*dr),complex)
    ff[:dr,:re]=factors[0][0];ff[dr:,re:]=factors[1][0]
    rr[:re,dr:]=-1j*factors[0][1];rr[re:,:dr]=1j*factors[1][1]
    solved=np.linalg.solve(kr,ff)
    d=np.eye(rank)-mm(rr,solved)
    r1=rr.copy();r1[:re]*=-1j;r1[re:]*=1j
    d1=-mm(r1,solved);d2=mm(rr,solved)
    values=np.linalg.solve(d,np.concatenate([d1,d2],axis=1));a,b=np.split(values,2,axis=1)
    a2=mm(a,a);c1=np.trace(a)
    LOW_RANK_STATS['maximum_pair_transfer_rank']=max(LOW_RANK_STATS.get('maximum_pair_transfer_rank',0),rank)
    LOW_RANK_STATS['maximum_discarded_transfer_singular_value']=max(LOW_RANK_STATS.get('maximum_discarded_transfer_singular_value',0.),max_discarded)
    LOW_RANK_STATS['relative_transfer_tolerance']=relative_tolerance
    return np.array([c1.real,(np.trace(b)-np.trace(a2)).real,
                     (-c1-3*np.trace(mm(a,b))+2*np.trace(mm(a2,a))).real])

def harmonics(h,s,left,right,order=8,gap_eV=.00018,pair_contact=.5):
    gap=gap_eV/RY;nodes,weights=np.polynomial.legendre.leggauss(order)
    edges=np.array([0,.01,.1,1,10,100])*gap
    freq=[];quad=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        freq.extend((nodes+1)*(hi-lo)/2+lo);quad.extend(weights*(hi-lo)/2)
    t=(nodes+1)/2;freq.extend(edges[-1]/(1-t));quad.extend(weights*edges[-1]/(2*(1-t)**2))
    value=np.zeros(3);bands=np.zeros((6,3))
    for index,(omega,weight) in enumerate(zip(freq,quad)):
        v=weight*current_derivatives_integrand_lowrank(h,s,left,right,omega,gap,pair_contact)
        value+=v;bands[index//order]+=v
    deriv=-2*value/(np.pi*gap)
    j0,j1,j2=deriv
    coeff=np.array([(9*j0+j2)/8,-j1/2,(j0+j2)/8])
    return coeff,deriv,-2*bands/(np.pi*gap)

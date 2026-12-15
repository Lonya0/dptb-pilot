"""Equilibrium nonorthogonal two-lead Green functions, without boundary modes."""
import numpy as np
from .linalg import matmul
def solve(a,b,**unused):return np.linalg.solve(a,b)

def adjoint(a):return a.conj().T

def inverse(a):
    return solve(a,np.eye(a.shape[0],dtype=complex),assume_a='gen',check_finite=False)

def surface_green(a0,forward,reverse,tolerance=2e-12,max_steps=100):
    """Lopez-Sancho decimation; forward and reverse use the SAME complex z."""
    surface=a0.copy();bulk=a0.copy();alpha=forward.copy();beta=reverse.copy()
    scale=max(1.,np.linalg.norm(a0,np.inf))
    for iteration in range(max_steps):
        rhs=np.concatenate((alpha,beta),axis=1)
        solved=solve(bulk,rhs,check_finite=False)
        ga,gb=np.split(solved,2,axis=1)
        agb=matmul(alpha,gb);bga=matmul(beta,ga)
        surface-=agb;bulk-=agb+bga
        alpha=-matmul(alpha,ga);beta=-matmul(beta,gb)
        if max(np.linalg.norm(alpha,np.inf),np.linalg.norm(beta,np.inf))<tolerance*scale:
            return inverse(surface),iteration+1
    raise RuntimeError('surface GF decimation did not converge')

def lead_surface(z,h0,s0,hp,sp,side):
    a0=z*s0-h0;plus=z*sp-hp;minus=z*adjoint(sp)-adjoint(hp)
    if side=='left':plus,minus=minus,plus
    return surface_green(a0,plus,minus)

def device_green(z,h,s,left,right,contacts,lead_greens=None):
    """Return the embedded central GF. Contacts contain H_CL/S_CL/H_CR/S_CR."""
    gl=lead_surface(z,*left,'left')[0] if lead_greens is None else lead_greens[0]
    gr=lead_surface(z,*right,'right')[0] if lead_greens is None else lead_greens[1]
    hl,sl,hr,sr=contacts
    al=z*sl-hl;arl=z*adjoint(sl)-adjoint(hl)
    ar=z*sr-hr;arr=z*adjoint(sr)-adjoint(hr)
    return inverse(z*s-h-matmul(matmul(al,gl),arl)-matmul(matmul(ar,gr),arr))

def density_grid(order=12,scale=1.):
    """Zero-temperature imaginary-axis contour, including bound states.

    D = .5 M_infinity + integral Hermitian(G(mu+i omega)) d omega/pi.
    Six subintervals resolve metallic low frequencies; the last extends to infinity.
    """
    t,w=np.polynomial.legendre.leggauss(order);t=(t+1)/2;w=w/2
    nodes=[];weights=[]
    edges=np.array([0,1e-3,1e-2,1e-1,1,10])*scale
    for a,b in zip(edges[:-1],edges[1:]):
        nodes.extend(a+(b-a)*t);weights.extend((b-a)*w)
    nodes.extend(edges[-1]+scale*t/(1-t));weights.extend(scale*w/(1-t)**2)
    return np.array(nodes),np.array(weights)/np.pi

def density_from_green(green,metric_inverse,mu=0.,order=12,spin_factor=2.):
    frequencies,weights=density_grid(order)
    d=.5*metric_inverse.astype(complex)
    for omega,weight in zip(frequencies,weights):
        g=green(mu+1j*omega)
        d+=weight*(g+adjoint(g))*.5
    return spin_factor*(d+adjoint(d))*.5

def fourier_blocks(h,s,theta,range_layers):
    """h,s: (nk_parallel,n_theta,norb,norb), theta in radians."""
    offsets=np.arange(-range_layers,range_layers+1)
    phases=np.exp(-1j*offsets[:,None]*theta[None,:])/len(theta)
    return np.einsum('rt,ktij->krij',phases,h),np.einsum('rt,ktij->krij',phases,s)

def assemble_layers(blocks,rows,columns):
    middle=blocks.shape[0]//2;n=blocks.shape[-1]
    result=np.zeros((len(rows)*n,len(columns)*n),complex)
    for i,a in enumerate(rows):
        for j,b in enumerate(columns):
            offset=b-a
            if abs(offset)<=middle:result[i*n:(i+1)*n,j*n:(j+1)*n]=blocks[middle+offset]
    return result

def principal_blocks(h,s):
    length=h.shape[0]//2
    indices=np.arange(length)
    return (assemble_layers(h,indices,indices),assemble_layers(s,indices,indices),
            assemble_layers(h,indices,indices+length),assemble_layers(s,indices,indices+length))

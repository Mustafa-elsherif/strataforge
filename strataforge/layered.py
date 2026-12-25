"""One-dimensional conservative finite-volume thermal model, implicit time stepping."""
import numpy as np
from scipy.linalg import solve_banded

def layered_heat(thickness,k,c,seconds,initial,left,right):
    L,K,C=[np.asarray(v,float) for v in (thickness,k,c)]
    if not (len(L)==len(K)==len(C) and 2<=len(L)<=4):raise ValueError('Layer arrays must have equal lengths')
    if not all(np.isfinite(v).all() for v in (L,K,C)) or np.any((L<.005)|(L>1)) or np.any((K<.01)|(K>400)) or np.any((C<10000)|(C>10_000_000)):raise ValueError('Layer property outside numerical screening bounds')
    n=24;dx=np.repeat(L/n,n);ks=np.repeat(K,n);cap=np.repeat(C,n)*dx
    x=np.cumsum(dx)-dx/2;g=1/(dx[:-1]/(2*ks[:-1])+dx[1:]/(2*ks[1:]));gl=np.r_[2*ks[0]/dx[0],g];gr=np.r_[g,2*ks[-1]/dx[-1]]
    steps=240;dt=seconds/steps;diag=cap/dt+gl+gr
    band=np.zeros((3,len(x)));band[1]=diag;band[0,1:]=-g;band[2,:-1]=-g
    u=np.full(len(x),initial,dtype=float);b=np.zeros(len(x));b[0]=gl[0]*left;b[-1]=gr[-1]*right
    for _ in range(steps):u=solve_banded((1,1),band,cap/dt*u+b)
    return dict(x_m=np.r_[0,x,L.sum()].tolist(),temperature_c=np.r_[left,u,right].tolist(),layers=len(L),cells=len(x),steps=steps,method='Implicit conservative finite-volume 1D heat conduction with harmonic interfacial conductance',scope='Illustrative constant layer properties, fixed boundary temperatures; no experimental validation, fire rating, chemistry or mechanical coupling')

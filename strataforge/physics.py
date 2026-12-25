"""Illustrative homogenization; assumptions are explicit, not a validated material simulation."""
import numpy as np
DENSITY=np.array([3150,2900,2300,1000,1100,2700,2650],float)
MODULUS=np.array([25,25,20,.01,.01,65,60],float)

def simulate(masses):
    m=np.asarray(masses,float)
    if m.shape!=(7,) or not np.isfinite(m).all() or (m<0).any() or m.sum()<=0:raise ValueError('Expected seven nonnegative ingredient masses')
    raw=m/DENSITY;v=raw/raw.sum()
    return dict(volume_fractions=v.tolist(),absolute_volume_m3=float(raw.sum()),voigt_gpa=float(v@MODULUS),reuss_gpa=float(1/(v@(1/MODULUS))),assumptions='Illustrative phase densities and elastic moduli; no hydration, porosity, reaction kinetics or validated stress simulation. 3D view is schematic.')

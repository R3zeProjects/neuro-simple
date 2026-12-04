"""Independent numerical cross-check using existing SciPy DOP853 solver.
Only the reduced HH subsystem is compared, not the full human-cell model.
Usage: python compare_scipy.py /path/to/bpcn_hh_trace
"""
import io
import subprocess
import sys
import numpy as np
import scipy
from scipy.integrate import solve_ivp


def trap(x, k):
    return k if abs(x/k) < 1e-10 else x/(-np.expm1(-x/k))


def rates(v):
    return (np.array([.1*trap(v+40,10), .07*np.exp(-(v+65)/20), .01*trap(v+55,10)]),
            np.array([4*np.exp(-(v+65)/18), 1/(1+np.exp(-(v+35)/10)), .125*np.exp(-(v+65)/80)]))


area=2*np.pi*10*20
cap=.01*area
ena,ek,ecl=.08617333262*310.15*np.log(np.array([140.,4.5,116.])/np.array([15.,130.,8.45]))/np.array([1.,1.,-1.])


def rhs(t,y):
    v,m,h,n=y
    a,b=rates(v)
    ion=area*(1.2*m**3*h*(v-ena)+.36*n**4*(v-ek)+.003*(v-ecl))
    return np.r_[(200-ion)/cap, a*(1-y[1:])-b*y[1:]]


if __name__ == '__main__':
    data=np.genfromtxt(io.StringIO(subprocess.check_output([sys.argv[1]],text=True)),delimiter=',',names=True)
    a,b=rates(-70.)
    sol=solve_ivp(rhs,(0.,data['time_ms'][-1]),np.r_[-70.,a/(a+b)],method='DOP853',rtol=1e-10,atol=1e-12,t_eval=data['time_ms'],max_step=.02)
    if not sol.success: raise RuntimeError(sol.message)
    err=data['v_mV']-sol.y[0]
    rmse=float(np.sqrt(np.mean(err**2)))
    peak=float(np.max(np.abs(err)))
    print(f'SciPy {scipy.__version__}; DOP853; samples={len(err)}; RMSE={rmse:.6f} mV; max abs error={peak:.6f} mV')
    if rmse>=.3 or peak>=2.: raise RuntimeError('HH numerical cross-check tolerance exceeded')
    print('PASS: independent HH numerical comparison (not human experimental validation)')

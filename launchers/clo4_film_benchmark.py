"""Conditional homogeneous film calibration; NOT an independent experimental validation.

Run with a local scientific Python. No FEniCS, WSL, or time integration required.
Reference: doi:10.1016/j.electacta.2019.05.166.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'clo4_film_calibration'
OUT.mkdir(parents=True, exist_ok=True)
F = 96485.33212
CV, XI, OMEGA, NU = 2.4e8, -0.153, 49e-6, 0.4
E = -XI * 3 * (1-NU) * F / OMEGA
MU, LAM = E/(2*(1+NU)), E*NU/((1+NU)*(1-2*NU))

def energy(c, stretches):
    js = 1 + OMEGA*c
    ee = np.asarray(stretches)/js**(1/3)
    logje = np.log(np.prod(ee))
    return js*(MU/2*(np.dot(ee, ee)-3)-MU*logje+LAM/2*logje**2)

def film(c):
    js = 1 + OMEGA*c
    swell = js**(1/3)
    def residual(lz):
        return MU*((lz/swell)**2-1) + LAM*np.log(lz/js)
    lz = brentq(residual, 0.5, 2.0, xtol=1e-14)
    sigma = js/lz*(MU*(1/swell**2-1)+LAM*np.log(lz/js))
    sigmaz = js/lz*residual(lz)
    return lz, sigma, sigmaz

def save_csv(name, rows):
    with (OUT/name).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

dv = np.linspace(0, 0.4, 81)
q = CV*dv
c = q/F
linear = XI*q
solutions = np.array([film(x) for x in c])
lz, sigma, sz = solutions.T
linear_ez = OMEGA*c*(1+NU)/(3*(1-NU))
save_csv('film_curves.csv', [dict(
    potential_V_SHE=float(.4+dv[i]), delta_potential_V=float(dv[i]),
    charge_increment_C_m3=float(q[i]), concentration_increment_mol_m3=float(c[i]),
    published_slope_reconstruction_Pa=float(linear[i]),
    finite_strain_model_Cauchy_inplane_Pa=float(sigma[i]),
    finite_strain_model_normal_Pa=float(sz[i]),
    finite_strain_thickness_increment=float(lz[i]-1),
    linear_thickness_increment=float(linear_ez[i]),
    free_isotropic_linear_stretch_increment=float((1+OMEGA*c[i])**(1/3)-1)
) for i in range(len(c))])

# Independent implementation checks, separate from calibration identity.
smallc = np.array([1., .1, .01])
small_errors = [abs(film(x)[1]/(XI*F*x)-1) for x in smallc]
lc, sc, _ = film(float(c[-1]))
h = 1e-6
p1_fd = (energy(c[-1], [1+h,1,lc])-energy(c[-1], [1-h,1,lc]))/(2*h)
derivative_error = abs(p1_fd/lc/sc-1)
checks = {
    'zero_charge_zero_stress': abs(sigma[0]) < 1e-5,
    'normal_traction_below_0p01_Pa': bool(np.max(np.abs(sz)) < .01),
    'small_strain_relative_error_below_1e_5': small_errors[-1] < 1e-5,
    'small_strain_error_decreases': bool(np.all(np.diff(small_errors)<0)),
    'energy_derivative_stress_error_below_1e_6': derivative_error < 1e-6,
    'positive_thickness': bool(np.all(lz>0)),
}
# Small-strain, constant-parameter conditional free-energy decomposition.
k_total = F**2/CV
k_mech = 2*E*OMEGA**2/(9*(1-NU))
k_mix = k_total-k_mech
checks['conditional_mixing_curvature_positive'] = k_mix > 0

# Identifiability scan: each Omega has a matching E, same measured slope.
factors = np.array([.5,.75,1,1.5,2.])
save_csv('nonunique_calibration.csv', [dict(
    omega_m3_mol=float(OMEGA*f), conditional_E_Pa=float(E/f),
    reconstructed_xi_V=float(-(E/f)*(OMEGA*f)/(3*(1-NU)*F)),
    conditional_volume_increment=float(OMEGA*f*c[-1])
) for f in factors])

fig, ax = plt.subplots(2,2,figsize=(11,8), constrained_layout=True)
ax[0,0].plot(.4+dv,q/1e6,color='#176b87')
ax[0,0].set(xlabel='Potential (V vs SHE)',ylabel='Charge increment (MC/m³)',title='(a) Published capacitance reconstruction')
ax[0,1].plot(q/1e6,linear/1e6,'--',label='Published slope (also calibration target)')
ax[0,1].plot(q/1e6,sigma/1e6,label='Finite-strain homogeneous model')
ax[0,1].fill_between(q/1e6,(-.153-.011)*q/1e6,(-.153+.011)*q/1e6,alpha=.15,label='Reported slope ±0.011 V; not a CI')
ax[0,1].set(xlabel='Charge increment (MC/m³)',ylabel='In-plane Cauchy stress (MPa)',title='(b) Clamped film, free normal traction')
ax[0,1].legend(fontsize=8)
ax[1,0].plot(.4+dv,100*(lz-1),label='Clamped thickness: finite strain')
ax[1,0].plot(.4+dv,100*linear_ez,'--',label='Clamped thickness: small strain')
ax[1,0].plot(.4+dv,100*((1+OMEGA*c)**(1/3)-1),':',label='Free isotropic stretch')
ax[1,0].set(xlabel='Potential (V vs SHE)',ylabel='Increment (%)',title='(c) Conditional swelling predictions')
ax[1,0].legend(fontsize=8)
ax[1,1].plot(OMEGA*factors*1e6,E/factors/1e9,'o-')
ax[1,1].set(xlabel='Assumed effective Ω (cm³/mol)',ylabel='Inferred E (GPa)',title='(d) Same slope does not identify E and Ω')
for a in ax.flat:
    a.grid(alpha=.2)
fig.suptitle('PPy/ClO₄⁻: conditional calibration, not independent validation',fontsize=14)
for ext in ['png','svg','pdf']:
    fig.savefig(OUT/f'film_benchmark.{ext}',dpi=220)
plt.close(fig)

summary = dict(
    status='CONDITIONAL_CALIBRATION_ONLY', source_doi='10.1016/j.electacta.2019.05.166',
    not_raw_experimental_points=True, not_FEM=True, not_dynamic_validation=True,
    assumed_stress_free_reference_V_SHE=.4, conditional_E_Pa=E,
    endpoint_concentration_increment_mol_m3=float(c[-1]),
    endpoint_published_slope_stress_Pa=float(linear[-1]),
    endpoint_finite_strain_stress_Pa=float(sigma[-1]),
    endpoint_model_vs_slope_relative_difference=float(sigma[-1]/linear[-1]-1),
    endpoint_thickness_increment=float(lz[-1]-1),
    conditional_total_curvature_J_m3_mol2=k_total,
    conditional_mechanical_curvature_J_m3_mol2=k_mech,
    conditional_intrinsic_curvature_J_m3_mol2=k_mix,
    small_strain_relative_errors=small_errors,
    energy_derivative_relative_error=derivative_error,
    checks={k:bool(v) for k,v in checks.items()},
    missing=['same-system D','low-frequency relaxation spectrum','reference prestress and ion inventory','independent swelling measurement'],
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    python=sys.version, numpy=np.__version__,
)
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
if not all(checks.values()):
    raise SystemExit('Implementation checks failed')

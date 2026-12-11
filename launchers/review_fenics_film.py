from pathlib import Path
import json,csv,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results'/'fenics_clo4_film'
refs=list(csv.DictReader((ROOT/'results'/'clo4_film_accuracy'/'runs.csv').open(encoding='utf-8-sig')))
rows=[]
for path in sorted(OUT.glob('n*/summary.json')):
    r=json.loads(path.read_text());n=r['n'];on=r['on']
    ref=next(x for x in refs if int(x['n'])==n and (x['on']=='True')==on and float(x['rtol'])==2e-8)
    fd=np.load(ROOT/'results'/'clo4_film_accuracy'/f'n{n}_on{int(on)}_tol2e-08_cap0.025.npz')
    fe=np.load(path.parent/'fields.npz');i=np.argmin(abs(fe['time']-1));j=np.argmin(abs(fd['t']-1))
    cs=2.4e8*.1/96485.33212
    r['H_error_pct']=100*(r['H']/float(ref['H'])-1)
    r['S_error_pct']=100*(r['S']/float(ref['S'])-1)
    r['endpoint_c_profile_error_normalized']=float(np.max(abs(fe['c'][i]-fd['state'][:n,j]*cs))/cs)
    r['endpoint_stress_profile_error_normalized']=float(np.max(abs(fe['stress'][i]-fd['stress'][:,j]))/np.max(abs(fd['stress'][:,j])))
    rows.append(r)
with (OUT/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
fine=[r for r in rows if r['dtmax']==.005]
on=next(r for r in fine if r['n']==24 and r['on']);off=next(r for r in fine if r['n']==24 and not r['on'])
checks=dict(mass=all(r['mass_error']<1e-8 for r in rows),
    positive_stretch=all(r['min_stretch']>0 for r in rows),
    fine_endpoint_H_error_under_0p01pct=all(abs(r['H_error_pct'])<.01 for r in fine),
    fine_peak_stress_error_under_0p1pct=all(abs(r['S_error_pct'])<.1 for r in fine),
    fine_c_profile_under_0p001_scale=all(r['endpoint_c_profile_error_normalized']<.001 for r in fine),
    fine_stress_profile_under_0p1pct=all(r['endpoint_stress_profile_error_normalized']<.001 for r in fine))
data=dict(checks=checks,H_reduction_pct=100*(1-on['H']/off['H']),S_reduction_pct=100*(1-on['S']/off['S']),
    fenics_source_sha256=hashlib.sha256((ROOT/'launchers'/'fenics_clo4_film.py').read_bytes()).hexdigest(),
    scope='g=.5, De=1, amplitude=1; not a full scan or experimental validation')
(OUT/'comparison_checks.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
fig,ax=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
rr=sorted([r for r in rows if r['n']==24 and r['on']],key=lambda r:r['dtmax'])
ax[0].loglog([r['dtmax'] for r in rr],[abs(r['S_error_pct']) for r in rr],'o-')
ax[0].set(xlabel='Maximum step / tD',ylabel='Peak stress difference from FV (%)',title='(a) Backward Euler refinement')
fe=np.load(OUT/'n48_dt0.005_on1'/'fields.npz');fd=np.load(ROOT/'results'/'clo4_film_accuracy'/'n48_on1_tol2e-08_cap0.025.npz')
i=np.argmin(abs(fe['time']-1));j=np.argmin(abs(fd['t']-1))
ax[1].plot(fd['x'],fd['state'][:48,j]*cs,label='Finite volume');ax[1].plot(fe['x'][i],fe['c'][i],'--',label='FEniCSx')
ax[1].set(xlabel='Reference depth / thickness',ylabel='Concentration increment (mol/m³)',title='(b) Charging endpoint, 48 cells')
ax[2].plot(fd['t'],np.max(abs(fd['stress']),axis=0)/1e6,label='Finite volume')
ax[2].plot(fe['time'],np.max(abs(fe['stress']),axis=1)/1e6,'--',label='FEniCSx')
ax[2].set(xlabel='Time / tD',ylabel='Maximum |stress| (MPa)',title='(c) Stress history, 48 cells')
for a in ax:a.grid(alpha=.2)
ax[1].legend();ax[2].legend()
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'cross_solver.{ext}',dpi=200)
print(json.dumps(data,indent=2));print(json.dumps(rows,indent=2))
if not all(checks.values()):raise SystemExit('Cross-solver check failed')

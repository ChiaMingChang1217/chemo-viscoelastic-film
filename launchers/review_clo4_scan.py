from pathlib import Path
import csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results'/'clo4_scan_v1'
def read(name):return list(csv.DictReader((OUT/name).open(encoding='utf-8-sig')))
manifest=json.loads((OUT/'manifest.json').read_text());cases=read('cases.csv');pairs=read('paired_effects.csv');ref=read('refinement_review.csv')
issues=[];mass=[];energy=[];mins=[];rest=[]
for j in manifest['jobs']:
    folder=ROOT/'results'/'fenics_film_energy'/f"n{j['n']}_dt{j['dt']:g}_g{j['g']:g}_De{j['de']:g}_on{int(j['on'])}"
    try:
        s=json.loads((folder/'summary.json').read_text())
        if s['source_sha256']!=manifest['solver_sha256']:issues.append(j['id']+': source mismatch')
        h=np.genfromtxt(folder/'history.csv',delimiter=',',names=True)
        if not all(np.all(np.isfinite(h[k])) for k in h.dtype.names):issues.append(j['id']+': nonfinite history')
        if abs(h['time'][-1]-6)>1e-10 or not np.all(np.diff(h['time'])>0):issues.append(j['id']+': incomplete time')
        if not (folder/'fields.npz').is_file():issues.append(j['id']+': missing fields')
        mass.append(float(np.max(abs(h['mass']-np.minimum(h['time'],1)))))
        mins.append(float(np.min(h['min_stretch'])))
        if j['on']:
            energy.append(s['energy_balance_relative']);rest.append(s['rest_energy_max_increase'])
    except Exception as e:issues.append(j['id']+': '+str(e))
base=[r for r in pairs if r['layer']=='base'];gs=sorted({float(r['g']) for r in base});des=sorted({float(r['De']) for r in base})
def grid(key):return np.array([[float(next(r[key] for r in base if float(r['g'])==g and float(r['De'])==de)) for de in des] for g in gs])
G,D=np.meshgrid(np.log10(des),gs)
fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
for ax,key,title,scale in zip(axes.flat,['H_reduction_pct','S_reduction_pct','H_on','S_on'],
    ['(a) Concentration contrast reduction (%)','(b) Peak stress reduction (%)','(c) Endpoint concentration contrast (mol/m³)','(d) Charging peak |stress| (MPa)'],[1,1,1,1e-6]):
    z=grid(key)*scale;cf=ax.contourf(G,D,z,levels=12,cmap='viridis');fig.colorbar(cf,ax=ax)
    ax.scatter(G,D,s=7,c='white',alpha=.6)
    ax.set(xlabel='log10(De)',ylabel='g = Einf / E0',title=title)
fig.suptitle('PPy-inspired clamped film: 81 computed pairs; contours interpolate the grid')
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'scan_contours.{ext}',dpi=220)
plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
for g in [gs[0],gs[4],gs[-1]]:
    rr=sorted([r for r in base if float(r['g'])==g],key=lambda r:float(r['De']))
    for a,key in zip(ax,['H_reduction_pct','S_reduction_pct']):a.semilogx([float(r['De']) for r in rr],[float(r[key]) for r in rr],'o-',label=f'g={g:g}')
ax[0].set(ylabel='Concentration contrast reduction (%)');ax[1].set(ylabel='Peak stress reduction (%)')
for a in ax:a.set_xlabel('De');a.grid(alpha=.2);a.legend()
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'scan_slices.{ext}',dpi=200)
extrema={}
for key in ['H_reduction_pct','S_reduction_pct','H_on','S_on']:
    lo=min(base,key=lambda r:float(r[key]));hi=max(base,key=lambda r:float(r[key]))
    extrema[key]=dict(min=float(lo[key]),min_g=float(lo['g']),min_De=float(lo['De']),max=float(hi[key]),max_g=float(hi['g']),max_De=float(hi['De']))
audit=dict(cases_checked=len(manifest['jobs']),base_pairs=len(base),issues=issues,
    solver_matches_current=hashlib.sha256((ROOT/'launchers'/'fenics_film_energy.py').read_bytes()).hexdigest()==manifest['solver_sha256'],
    max_mass_error=max(mass),min_stretch=min(mins),max_on_energy_relative=max(energy),max_rest_energy_increment=max(rest),
    refinement_max={key:max(float(r[key]) for r in ref) for key in ['H_relative_difference','S_relative_difference','H_effect_difference_pp','S_effect_difference_pp']},
    extrema=extrema,status='EXPLORATORY_DATA_AUDITED_NOT_MATERIAL_VALIDATED')
(OUT/'independent_review.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
print(json.dumps(audit,indent=2))

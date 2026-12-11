from pathlib import Path
import csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as tri
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results'/'clo4_scan_v2';FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
def read(folder,name):return list(csv.DictReader((folder/name).open(encoding='utf-8-sig')))
old=[r for r in read(ROOT/'results'/'clo4_scan_v1','paired_effects.csv') if r['layer']=='base']
new=[r for r in read(OUT,'paired_effects.csv') if r['layer']=='base'];combined=old+new
cases=read(OUT,'cases.csv');refs=read(OUT,'refinement_review.csv');manifest=json.loads((OUT/'manifest.json').read_text())
issues=[];mass=[];energy=[]
for job in manifest['jobs']:
    folder=ROOT/'results'/'fenics_film_energy'/f"n{job['n']}_dt{job['dt']:g}_g{job['g']:g}_De{job['de']:g}_on{int(job['on'])}"
    try:
        s=json.loads((folder/'summary.json').read_text())
        if s['source_sha256']!=manifest['solver_sha256']:issues.append(job['id']+':source')
        h=np.genfromtxt(folder/'history.csv',delimiter=',',names=True)
        if not all(np.all(np.isfinite(h[k])) for k in h.dtype.names):issues.append(job['id']+':nonfinite')
        if abs(h['time'][-1]-6)>1e-10 or not np.all(np.diff(h['time'])>0):issues.append(job['id']+':time')
        if not (folder/'fields.npz').is_file():issues.append(job['id']+':fields missing')
        mass.append(float(np.max(abs(h['mass']-np.minimum(h['time'],1)))))
        if job['on']:energy.append(s['energy_balance_relative'])
    except Exception as e:issues.append(job['id']+':'+str(e))
def values(rows,key):return np.array([float(r[key]) for r in rows])
def draw(ax,rows,key,levels,title,scale=1):
    x=np.log10(values(rows,'De'));y=values(rows,'g');z=values(rows,key)*scale
    obj=ax.tricontourf(tri.Triangulation(x,y),z,levels=levels,cmap='viridis',extend='neither')
    ax.scatter(x,y,s=3,c='white',alpha=.45);ax.set(title=title,xlabel='log10(De)',ylabel='g = Einf / E0')
    return obj
def save(fig,name):
    for ext in ['png','svg','pdf']:fig.savefig(FIG/f'{name}.{ext}',dpi=210)
    plt.close(fig)
fig,ax=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
for i,(key,label) in enumerate([('H_reduction_pct','Concentration contrast reduction (%)'),('S_reduction_pct','Peak stress reduction (%)')]):
    z=values(combined,key);levels=np.linspace(z.min(),z.max(),17)
    for j,(rows,title) in enumerate([(old,'Original: 81 pairs'),(combined,'Expanded: 481 pairs')]):
        cf=draw(ax[i,j],rows,key,levels,f'{title}\n{label}');fig.colorbar(cf,ax=ax[i,j])
fig.suptitle('Matched color scales; piecewise-linear interpolation of computed points')
save(fig,'old_vs_expanded_contours')
# Paired absolute observables with identical scales across off/on.
absolute=[]
for r in combined:
    rr=dict(r);rr['H_off']=float(r['H_on'])/(1-float(r['H_reduction_pct'])/100);rr['S_off']=float(r['S_on'])/(1-float(r['S_reduction_pct'])/100);absolute.append(rr)
fig,ax=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
for i,(key,scale,label) in enumerate([('H',1,'Endpoint contrast (mol/m³)'),('S',1e-6,'Charging peak |stress| (MPa)')]):
    z=np.r_[values(absolute,key+'_off'),values(absolute,key+'_on')]*scale;levels=np.linspace(z.min(),z.max(),17)
    for j,mode in enumerate(['off','on']):
        cf=draw(ax[i,j],absolute,key+'_'+mode,levels,f'Feedback {mode}: {label}',scale);fig.colorbar(cf,ax=ax[i,j])
fig.suptitle('481 parameter pairs; common scale within each row')
save(fig,'feedback_on_off_contours')
fig,ax=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
z=values(combined,'S_reduction_pct');levels=np.linspace(z.min(),max(values(old,'S_reduction_pct')),24)
for a,rows,title in zip(ax,[old,combined],['Original grid: local view','Expanded sampling: local view']):
    cf=draw(a,rows,'S_reduction_pct',levels,title);a.set_xlim(np.log10(.15),np.log10(.7));a.set_ylim(.25,.45);fig.colorbar(cf,ax=a,label='Peak stress reduction (%)')
fig.suptitle('Stress-response valley: same interpolation method and color scale')
save(fig,'valley_comparison')
extrema={}
for key in ['H_reduction_pct','S_reduction_pct']:
    rr=min(combined,key=lambda r:float(r[key]));hi=max(combined,key=lambda r:float(r[key]))
    extrema[key]=dict(min=float(rr[key]),g_at_min=float(rr['g']),De_at_min=float(rr['De']),max=float(hi[key]))
audit=dict(completed_checked=len(manifest['jobs']),new_pairs=len(new),combined_pairs=len(combined),issues=issues,
    current_source_matches=hashlib.sha256((ROOT/'launchers'/'fenics_film_energy.py').read_bytes()).hexdigest()==manifest['solver_sha256'],
    max_mass_error=max(mass),max_on_energy_relative=max(energy),extrema=extrema,
    refinement_max={key:max(float(r[key]) for r in refs) for key in ['H_relative_difference','S_relative_difference','H_effect_difference_pp','S_effect_difference_pp']})
(OUT/'independent_review.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
with (OUT/'combined_481_plot_data.csv').open('w',encoding='utf-8-sig',newline='') as f:
    keys=['g','De','H_on','H_off','S_on','S_off','H_reduction_pct','S_reduction_pct'];w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(absolute)
print(json.dumps(audit,indent=2))

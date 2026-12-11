from pathlib import Path
import numpy as np,csv
from clo4_finite_film import constit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results'/'film_story';rows=[]
for de in [.1,.316228,1.]:
    d=[]
    for on in [0,1]:
        z=np.load(ROOT/'results'/'fenics_film_energy'/f'n96_dt0.0025_g0.25_De{de:g}_on{on}'/'fields.npz')
        i=np.argmin(abs(z['time']-1));d.append({k:z[k][i,-1] for k in ['c','a','b','stress']})
    def sig(c,a,b):return float(constit(np.array([c]),np.array([a]),np.array([b]),.25)[1][0])
    s00=sig(d[0]['c'],d[0]['a'],d[0]['b']);s11=sig(d[1]['c'],d[1]['a'],d[1]['b'])
    s10=sig(d[1]['c'],d[0]['a'],d[0]['b']);s01=sig(d[0]['c'],d[1]['a'],d[1]['b'])
    # Symmetric two-factor decomposition of signed stress change; initial stresses are compressive.
    dc=.5*((s10-s00)+(s11-s01));dv=.5*((s01-s00)+(s11-s10))
    rows.append(dict(De=de,concentration_contribution_Pa=dc,memory_contribution_Pa=dv,total_stress_change_Pa=s11-s00,
        reconstruction_error_Pa=dc+dv-(s11-s00),off_local_solve_vs_FE_Pa=s00-d[0]['stress'],on_local_solve_vs_FE_Pa=s11-d[1]['stress'],
        surface_c_off=d[0]['c'],surface_c_on=d[1]['c']))
with (OUT/'memory_decomposition.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
fig,ax=plt.subplots(figsize=(8,4.5),constrained_layout=True);x=np.arange(3)
for shift,key,label in [(-.25,'concentration_contribution_Pa','Concentration contribution'),(0,'memory_contribution_Pa','Memory contribution'),(.25,'total_stress_change_Pa','Net change')]:
    ax.bar(x+shift,[r[key]/1000 for r in rows],width=.25,label=label)
ax.axhline(0,color='k',lw=.8);ax.set_xticks(x,[str(r['De']) for r in rows]);ax.set(xlabel='De',ylabel='Signed in-plane stress change (kPa)',title='At t/tD=1, outermost cell; positive = less compression');ax.legend()
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'memory_decomposition.{ext}',dpi=200)
print(rows)

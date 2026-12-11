"""Replot matched profiles and signed on-minus-off differences, without solving."""
from pathlib import Path
import numpy as np,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'MRC_submission_20261211'
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
fig,ax=plt.subplots(2,2,figsize=(11,6.8),layout='constrained');rows=[]
for j,de in enumerate([.1,.316228,1.]):
    states=[]
    for on in [0,1]:
        path=ROOT/'results/fenics_film_energy'/f'n96_dt0.0025_g0.25_De{de:g}_on{on}/fields.npz'
        with np.load(path) as z:
            i=int(np.argmin(abs(z['time']-1)))
            assert abs(float(z['time'][i])-1)<1e-12
            states.append({k:z[k][i].copy() for k in ['x','c','stress']})
        for k,key,scale in [(0,'c',1),(1,'stress',1e-6)]:
            ax[0,k].plot(states[-1]['x'],states[-1][key]*scale,color=f'C{j}',ls='-' if on else '--',label=f'De = {de:g}, '+('on' if on else 'off'))
    off,on=states;assert np.allclose(off['x'],on['x'],rtol=0,atol=1e-12)
    dc=on['c']-off['c'];ds=on['stress']-off['stress']
    ax[1,0].plot(on['x'],dc,color=f'C{j}',label=f'De = {de:g}')
    ax[1,1].plot(on['x'],ds/1000,color=f'C{j}')
    rows.extend(dict(De=de,X_over_L=x,c_off_mol_m3=c0,c_on_mol_m3=c1,delta_c_mol_m3=d,stress_off_Pa=s0,stress_on_Pa=s1,delta_stress_Pa=s) for x,c0,c1,d,s0,s1,s in zip(on['x'],off['c'],on['c'],dc,off['stress'],on['stress'],ds))
for a,title,y in zip(ax.flat,['(a) Concentration','(b) In-plane stress','(c) Concentration difference','(d) Stress difference'],[r'$c$ (mol m$^{-3}$)',r'$\sigma_{\parallel}$ (MPa)',r'$c_{\mathrm{on}}-c_{\mathrm{off}}$ (mol m$^{-3}$)',r'$\sigma_{\mathrm{on}}-\sigma_{\mathrm{off}}$ (kPa)']):
    a.set(xlabel=r'$X/L$',ylabel=y,title=title);a.grid(alpha=.2)
ax[0,0].legend(fontsize=8,ncol=2);ax[1,0].legend(fontsize=9)
for a in ax[1]:a.axhline(0,color='k',lw=.7)
for ext in ['png','pdf','svg']:fig.savefig(OUT/'figures'/f'Fig4_matched_profiles.{ext}',dpi=400,bbox_inches='tight')
with (OUT/'data/matched_profile_differences.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('Saved four-panel profiles and 288 paired profile rows.')

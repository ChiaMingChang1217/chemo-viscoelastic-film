from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'manuscript_20261211/figures'
def save(fig,name):
    for ext in ['png','svg','pdf']:fig.savefig(OUT/f'{name}.{ext}',dpi=250,bbox_inches='tight')
    plt.close(fig)
rows=list(csv.DictReader((ROOT/'results/fenics_clo4_film/comparison.csv').open(encoding='utf-8-sig')))
rr=sorted([r for r in rows if r['n']=='24' and r['on']=='True'],key=lambda r:float(r['dtmax']))
fig,ax=plt.subplots(1,3,figsize=(12,4),layout='constrained')
ax[0].loglog([float(r['dtmax']) for r in rr],[abs(float(r['S_error_pct'])) for r in rr],'o-')
ax[0].set(xlabel=r'Maximum step $\Delta t_{\max}/t_D$',ylabel='Peak stress difference from FV (%)',title='(a) Time refinement, 24 cells')
fe=np.load(ROOT/'results/fenics_clo4_film/n48_dt0.005_on1/fields.npz');fd=np.load(ROOT/'results/clo4_film_accuracy/n48_on1_tol2e-08_cap0.025.npz');i=np.argmin(abs(fe['time']-1));j=np.argmin(abs(fd['t']-1));cs=2.4e8*.1/96485.33212
ax[1].plot(fd['x'],fd['state'][:48,j]*cs,label='Finite volume');ax[1].plot(fe['x'][i],fe['c'][i],'--',label='FEniCSx')
ax[1].set(xlabel=r'$X/L$',ylabel=r'$c$ (mol m$^{-3}$)',title='(b) Insertion endpoint, 48 cells')
ax[2].plot(fd['t'],np.max(abs(fd['stress']),axis=0)/1e6,label='Finite volume');ax[2].plot(fe['time'],np.max(abs(fe['stress']),axis=1)/1e6,'--',label='FEniCSx')
ax[2].set(xlabel=r'$t/t_D$',ylabel=r'Maximum $|\sigma_{\parallel}|$ (MPa)',title='(c) Stress history, 48 cells')
for a in ax:a.grid(alpha=.2)
ax[1].legend(fontsize=8);ax[2].legend(fontsize=8);save(fig,'Fig2_cross_solver')
fields={}
for de in [.1,.316228,1.]:
    for on in [0,1]:fields[de,on]=np.load(ROOT/'results/fenics_film_energy'/f'n96_dt0.0025_g0.25_De{de:g}_on{on}/fields.npz')
fig,axes=plt.subplots(3,2,figsize=(10,9),layout='constrained')
for row,(key,label,scale) in enumerate([('c',r'$c$ (mol m$^{-3}$)',1),('stress',r'$\sigma_{\parallel}$ (MPa)',1e-6),('flux_mech',r'$N_{\mathrm{mech}}/N^*$',1)]):
    vals=[fields[.316228,on][key][fields[.316228,on]['time']<=2]*scale for on in [0,1]];lo=min(v.min() for v in vals);hi=max(v.max() for v in vals)
    for on in [0,1]:
        d=fields[.316228,on];sel=d['time']<=2;h=axes[row,on].pcolormesh(d['x'][0],d['time'][sel],vals[on],shading='auto',vmin=lo,vmax=hi,rasterized=True)
        fig.colorbar(h,ax=axes[row,on],label=label);axes[row,on].axhline(1,c='white',ls='--',lw=.8);axes[row,on].set(xlabel=r'$X/L$',ylabel=r'$t/t_D$',title='Feedback '+('ON' if on else 'OFF'))
fig.suptitle(r'Computed fields: $g=0.25$, $\mathrm{De}=0.316228$');save(fig,'FigS2_fields')
fig,ax=plt.subplots(1,3,figsize=(12,4),layout='constrained')
for de in [.1,.316228,1.]:
    off,on=fields[de,0],fields[de,1];t=on['time'];sel=(t>.02)&(t<=1+1e-10)
    soff=np.interp(t,off['time'],np.max(abs(off['stress']),axis=1));son=np.max(abs(on['stress']),axis=1)
    hoff=np.interp(t,off['time'],np.ptp(off['c'],axis=1));hon=np.ptp(on['c'],axis=1)
    ax[0].plot(t[sel],100*(1-son[sel]/soff[sel]),label=f'De={de:g}');ax[1].plot(t[sel],100*(1-hon[sel]/hoff[sel]),label=f'De={de:g}')
    i=np.argmin(abs(t-1));ax[2].plot(on['x'][i],on['flux_mech'][i],label=f'De={de:g}')
ax[0].set(xlabel=r'$t/t_D$',ylabel='Instantaneous stress reduction (%)');ax[1].set(xlabel=r'$t/t_D$',ylabel='Instantaneous contrast reduction (%)');ax[2].set(xlabel=r'$X/L$',ylabel=r'$N_{\mathrm{mech}}/N^*$ at $t/t_D=1$')
for a in ax:a.grid(alpha=.2);a.legend(fontsize=8)
save(fig,'FigS3_same_time')
print('Scientific plot subscripts updated from saved numerical data.')
import matplotlib.tri as tri
def readrows(path):return list(csv.DictReader(path.open(encoding='utf-8-sig')))
combined=readrows(ROOT/'results/clo4_scan_v2/combined_481_plot_data.csv')
old=[r for r in readrows(ROOT/'results/clo4_scan_v1/paired_effects.csv') if r['layer']=='base']
fig,ax=plt.subplots(2,2,figsize=(10,8),layout='constrained')
for row,key in enumerate(['H_reduction_pct','S_reduction_pct']):
    allv=np.array([float(r[key]) for r in combined]);levels=np.linspace(allv.min(),allv.max(),19)
    for col,rr in enumerate([old,combined]):
        g=np.array([float(r['g']) for r in rr]);de=np.log10([float(r['De']) for r in rr]);v=np.array([float(r[key]) for r in rr]);h=ax[row,col].tricontourf(tri.Triangulation(g,de),v,levels=levels,cmap='viridis',extend='both');ax[row,col].scatter(g,de,c='k',s=2,alpha=.3)
        ax[row,col].set(xlabel=r'$g$',ylabel=r'$\log_{10}\mathrm{De}$',title=('Initial: 81 pairs' if col==0 else 'Expanded: 481 pairs')+(' — '+r'$R_H$' if row==0 else ' — '+r'$R_S$'))
        fig.colorbar(h,ax=ax[row,col],label='Reduction (%)')
save(fig,'FigS1_old_vs_expanded')
fig,ax=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
g=np.array([float(r['g']) for r in combined]);de=np.log10([float(r['De']) for r in combined]);mesh=tri.Triangulation(g,de)
for a,key,title in zip(ax,['H_reduction_pct','S_reduction_pct'],[r'(a) Concentration reduction $R_H$',r'(b) Peak-stress reduction $R_S$']):
    h=a.tricontourf(mesh,[float(r[key]) for r in combined],levels=18);fig.colorbar(h,ax=a,label='Reduction (%)');a.scatter(g,de,s=2,c='k',alpha=.2);a.set(xlabel=r'Equilibrium / instantaneous modulus, $g$',ylabel=r'$\log_{10}\mathrm{De}$',title=title)
save(fig,'Fig3_response_maps')
pred=readrows(ROOT/'results/film_story/heldout_predictions.csv');fig,ax=plt.subplots(2,2,figsize=(10,8),layout='constrained')
for col,target in enumerate(['H','S']):
    y=np.array([float(r[target+'_true']) for r in pred]);yp=np.array([float(r[target+'_pred']) for r in pred]);err=abs(yp-y)
    ax[0,col].scatter(y,yp,s=15);lo=min(y.min(),yp.min());hi=max(y.max(),yp.max());ax[0,col].plot([lo,hi],[lo,hi],'k--',lw=1)
    ax[0,col].set(xlabel=r'FEM $R_'+target+r'$ (%)',ylabel=r'Predicted $R_'+target+r'$ (%)',title='Concentration contrast' if col==0 else 'Peak stress')
    h=ax[1,col].scatter(np.log10([float(r['De']) for r in pred]),[float(r['g']) for r in pred],c=err,cmap='magma',s=35);fig.colorbar(h,ax=ax[1,col],label='Absolute error (percentage points)');ax[1,col].set(xlabel=r'$\log_{10}\mathrm{De}$',ylabel=r'$g$',title='80 reserved parameter locations')
fig.suptitle(r'Matérn-5/2 Gaussian process; training-selected $\ell=1$');save(fig,'Fig6_ml_holdout')

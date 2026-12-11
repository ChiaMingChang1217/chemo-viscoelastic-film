"""Reproduce paper figures and common-coordinate refinement from saved FEM fields."""
from pathlib import Path
import csv,json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from clo4_finite_film import constit
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'manuscript_20261211'; FIG=OUT/'figures'; DATA=OUT/'data'
FIG.mkdir(parents=True,exist_ok=True);DATA.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'savefig.dpi':250})
def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(FIG/f'{name}.{ext}',bbox_inches='tight')
    plt.close(fig)
rows=[]
for de in [.1,.316228,1.]:
    for n,dt in [(96,.0025),(192,.00125)]:
        states=[]
        for on in [0,1]:
            z=np.load(ROOT/'results/fenics_film_energy'/f'n{n}_dt{dt:g}_g0.25_De{de:g}_on{on}/fields.npz')
            i=np.argmin(abs(z['time']-1)); x=z['x'][i]; xp=1-1/192
            states.append({k:float(np.interp(xp,x,z[k][i])) for k in ['c','a','b','stress']})
        def sig(c,a,b):return float(constit(np.array([c]),np.array([a]),np.array([b]),.25)[1][0])
        off,on=states
        s00=sig(off['c'],off['a'],off['b']);s11=sig(on['c'],on['a'],on['b'])
        s10=sig(on['c'],off['a'],off['b']);s01=sig(off['c'],on['a'],on['b'])
        cc=.5*(s10-s00+s11-s01);mm=.5*(s01-s00+s11-s10)
        rows.append(dict(De=de,cells=n,dt=dt,X_over_L=xp,concentration_kPa=cc/1000,memory_kPa=mm/1000,net_kPa=(s11-s00)/1000,offset_pct=-100*mm/cc,closure_Pa=cc+mm-s11+s00))
with (DATA/'mechanism_refinement.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(json.dumps(rows,indent=2))
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for n,marker in [(96,'o'),(192,'x')]:
    r=[r for r in rows if r['cells']==n]
    for key,label,col in [('concentration_kPa','Concentration','C0'),('memory_kPa','Memory','C1'),('net_kPa','Net','C2')]:
        axes[0].plot([a['De'] for a in r],[a[key] for a in r],marker=marker,color=col,ls='-' if n==96 else '--',label=f'{label}, {n} cells')
    axes[1].plot([a['De'] for a in r],[a['offset_pct'] for a in r],marker=marker,label=f'{n} cells')
for ax in axes:ax.set_xscale('log');ax.set_xlabel('De');ax.grid(alpha=.2)
axes[0].set_ylabel('Signed stress contribution (kPa)');axes[0].axhline(0,c='k',lw=.6);axes[0].legend(fontsize=8,ncol=2)
axes[1].set_ylabel('Memory offset / concentration relief (%)');axes[1].legend()
axes[0].set_title('(a) Symmetric state-swap decomposition');axes[1].set_title('(b) Cancellation of concentration relief')
save(fig,'Fig5_memory_refinement')
with (ROOT/'results/clo4_scan_v2/combined_481_plot_data.csv').open(encoding='utf-8-sig') as f: rr=list(csv.DictReader(f))
g=np.array([float(r['g']) for r in rr]);de=np.array([float(r['De']) for r in rr]);mesh=tri.Triangulation(g,np.log10(de))
fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
for ax,key,title in zip(axes,['H_reduction_pct','S_reduction_pct'],['(a) Concentration-contrast reduction','(b) Insertion-window peak-stress reduction']):
    val=np.array([float(r[key]) for r in rr]);h=ax.tricontourf(mesh,val,levels=18,cmap='viridis');fig.colorbar(h,ax=ax,label='Reduction (%)');ax.scatter(g,np.log10(de),s=2,c='k',alpha=.22);ax.set(xlabel='Equilibrium / instantaneous modulus, g',ylabel='log10 De',title=title)
save(fig,'Fig3_response_maps')
fig,ax=plt.subplots(figsize=(10,3.3));ax.set_xlim(0,10);ax.set_ylim(0,4);ax.axis('off')
from matplotlib.patches import Rectangle
ax.add_patch(Rectangle((.4,.5),3,.4,fc='#636363'));ax.add_patch(Rectangle((.4,.9),3,2,fc='#b8dfeb',ec='#263d53'))
for x in np.linspace(.7,3.1,6):ax.annotate('',xy=(x,2.75),xytext=(x,3.5),arrowprops={'arrowstyle':'->','color':'#263d53','lw':1.5})
ax.text(1.9,3.75,'Prescribed inward ion flux',ha='center');ax.text(1.9,1.8,'PPy-inspired film\nIn-plane stretches = 1',ha='center');ax.text(1.9,.15,'Rigid substrate: u = 0, N = 0',ha='center')
ax.annotate('',xy=(3.8,2.9),xytext=(3.8,.9),arrowprops={'arrowstyle':'<->'});ax.text(4,1.9,'L');ax.text(.1,3,'X = L');ax.text(.1,.7,'X = 0')
ax.text(5.3,3.1,'Concentration → swelling → stress',fontsize=12)
ax.text(5.3,2.3,'Stress + viscous memory → chemical potential',fontsize=11)
ax.text(5.3,1.5,'Chemical-potential gradient → redistribution',fontsize=11)
ax.text(5.3,.6,r'Insert: $0$–$1\,t_D$     Rest: $1$–$6\,t_D$',fontsize=12)
save(fig,'Fig1_film_model')
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for de in [.1,.316228,1]:
    for on in [0,1]:
        z=np.load(ROOT/'results/fenics_film_energy'/f'n96_dt0.0025_g0.25_De{de:g}_on{on}/fields.npz');idx=np.argmin(abs(z['time']-1))
        for ax,key,scale in [(axes[0],'c',1),(axes[1],'stress',1e-6)]:ax.plot(z['x'][idx],z[key][idx]*scale,ls='-' if on else '--',label=f'De={de:g}, '+('on' if on else 'off'))
axes[0].set(xlabel=r'$X/L$',ylabel='Concentration increment (mol m$^{-3}$)',title=r'(a) Concentration at $t/t_D = 1$')
axes[1].set(xlabel=r'$X/L$',ylabel='In-plane Cauchy stress (MPa)',title='(b) Stress at the same instant')
for ax in axes:ax.grid(alpha=.2)
axes[0].legend(fontsize=8,ncol=2);save(fig,'Fig4_matched_profiles')

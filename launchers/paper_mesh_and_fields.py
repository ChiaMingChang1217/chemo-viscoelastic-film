"""True saved film fields; uniform interval meshes reconstructed and checked against saved centers."""
from pathlib import Path
import numpy as np,csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'manuscript_20261211';FIG=OUT/'figures';DATA=OUT/'data'
plt.rcParams.update({'font.size':11})
def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(FIG/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained');meshrows=[]
for j,(n,dt) in enumerate([(96,.0025),(192,.00125)]):
    z=np.load(ROOT/'results/fenics_film_energy'/f'n{n}_dt{dt:g}_g0.25_De0.316228_on1/fields.npz')
    nodes=np.linspace(0,1,n+1);centers=(nodes[1:]+nodes[:-1])/2
    assert np.allclose(centers,z['x'][0],rtol=0,atol=1e-12)
    for i in range(n):meshrows.append(dict(cells=n,element=i,left_X_over_L=nodes[i],right_X_over_L=nodes[i+1],center_X_over_L=centers[i]))
    for k,ax in enumerate(axes[j]):
        ax.add_patch(Rectangle((0,0),1,1,fc='#e2f0f4',ec='k',lw=1))
        for x in nodes:ax.axhline(x,color='#405d6b',lw=.45)
        ax.plot(np.full(n+1,.25),nodes,'o',ms=2.5,color='C0',label='P1 vertices (c, chemical potential)')
        ax.plot(np.full(n,.65),centers,'o',ms=2,color='C3',label='Additional P2 displacement points')
        ax.set_xlim(-.05,1.05);ax.set_xticks([]);ax.set_ylabel('Reference thickness X/L')
        ax.set_ylim(0,1) if k==0 else ax.set_ylim(.9,1.002)
        ax.set_title(f'({chr(97+2*j+k)}) {n} cells'+(' — full thickness' if k==0 else ' — outer 10%'))
        if k==0:ax.text(.5,.02,'Substrate',ha='center',va='bottom',bbox=dict(fc='white',alpha=.9,ec='none'))
        if j==0 and k==1:ax.legend(loc='lower left',fontsize=7)
fig.supxlabel('Lateral extent is illustrative; the computational mesh is one-dimensional',fontsize=10)
save(fig,'Fig2_actual_mesh')
with (DATA/'actual_interval_mesh.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=meshrows[0]);w.writeheader();w.writerows(meshrows)
zs=[np.load(ROOT/'results/fenics_film_energy'/f'n96_dt0.0025_g0.25_De0.316228_on{on}/fields.npz') for on in [0,1]]
rows=[]
for target in [1.,2.]:
    idx=[int(np.argmin(abs(z['time']-target))) for z in zs]
    # t=2 is not necessarily a stored step; interpolate in time at every cell.
    values=[]
    for z in zs:
        values.append({key:np.array([np.interp(target,z['time'],z[key][:,i]) for i in range(96)]) for key in ['c','stress','stretch','flux_mix','flux_mech']})
    fig,axes=plt.subplots(2,3,figsize=(10,7),layout='constrained')
    for r,key,scale,label in [(0,'c',1,'Concentration increment (mol m$^{-3}$)'),(1,'stress',1e-6,'In-plane Cauchy stress (MPa)')]:
        arrays=[v[key]*scale for v in values];vmin=min(a.min() for a in arrays);vmax=max(a.max() for a in arrays)
        for j in range(3):
            arr=arrays[j] if j<2 else arrays[1]-arrays[0]
            lo,hi=(vmin,vmax) if j<2 else (-max(abs(arr)),max(abs(arr)))
            h=axes[r,j].pcolormesh(np.linspace(0,1,9),np.linspace(0,1,97),np.repeat(arr[:,None],8,axis=1),vmin=lo,vmax=hi,cmap='viridis' if j<2 else 'coolwarm',rasterized=True)
            axes[r,j].set(xticks=[],ylabel='X/L' if j==0 else '',title=('Feedback OFF','Feedback ON','ON − OFF')[j]);fig.colorbar(h,ax=axes[r,j],label=label if j==0 else 'Difference' if j==2 else '')
    fig.suptitle(r'Saved finite-element fields: $g = 0.25$, $\mathrm{De} = 0.316228$, $t/t_D = '+f'{target:g}$',fontsize=12)
    fig.supxlabel('Fields are uniform in-plane; strips extend the computed 1D thickness profiles',fontsize=10)
    save(fig,'Fig6_computed_film_fields' if target==1 else 'FigS4_rest_fields')
    for i,x in enumerate(zs[0]['x'][0]):
        row={'time_over_tD':target,'X_over_L':x}
        for on,v in enumerate(values):
            for key in v:row[f'{key}_on{on}']=v[key][i]
        rows.append(row)
with (DATA/'film_field_snapshots.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(DATA/'mesh_and_field_provenance.json').write_text(json.dumps({'mesh':'Uniform interval nodes from the production mesh constructor, checked against all saved cell centers. Lateral extent is illustrative, not a 2D mesh.','fields':'n96_dt0.0025_g0.25_De0.316228_on0 and on1/fields.npz','time_1':'Exact insertion endpoint','time_2':'Linear interpolation in time of saved fields; no additional FEM solve'},indent=2),encoding='utf-8')
print('Mesh and computed film fields saved, with CSV provenance.')

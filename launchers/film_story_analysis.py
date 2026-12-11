from pathlib import Path
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='1'
import csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import LinearNDInterpolator,NearestNDInterpolator
from sklearn.model_selection import KFold
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error,r2_score
import joblib
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results'/'film_story';OUT.mkdir(exist_ok=True)
def save(fig,name):
    for ext in ['png','svg','pdf']:fig.savefig(OUT/f'{name}.{ext}',dpi=200)
    plt.close(fig)
def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

# Real field comparisons at exactly the same g and charge protocol.
des=[.1,.316228,1.];fields={};metrics=[]
for de in des:
    for on in [0,1]:
        p=ROOT/'results'/'fenics_film_energy'/f'n96_dt0.0025_g0.25_De{de:g}_on{on}'/'fields.npz'
        with np.load(p) as d:fields[de,on]={k:d[k] for k in d.files}
        d=fields[de,on];sel=d['time']<=1+1e-10;ss=np.abs(d['stress'][sel]);it,ix=np.unravel_index(np.argmax(ss),ss.shape)
        metrics.append(dict(g=.25,De=de,on=on,peak_time=float(d['time'][sel][it]),peak_x=float(d['x'][0,ix]),peak_stress_Pa=float(ss[it,ix])))
write('peak_locations.csv',metrics)
for de in des:
    fig,axes=plt.subplots(3,2,figsize=(10,10),constrained_layout=True)
    for row,(key,label,scale) in enumerate([('c','Concentration increment (mol/m³)',1),('stress','In-plane stress (MPa)',1e-6),('flux_mech','Mechanical flux (normalized)',1)]):
        vals=[fields[de,on][key][fields[de,on]['time']<=2]*scale for on in [0,1]]
        vmin=min(v.min() for v in vals);vmax=max(v.max() for v in vals)
        if vmax-vmin<1e-12:vmax=vmin+1e-12
        for on in [0,1]:
            d=fields[de,on];sel=d['time']<=2
            im=axes[row,on].pcolormesh(d['x'][0],d['time'][sel],vals[on],shading='auto',vmin=vmin,vmax=vmax,cmap='viridis',rasterized=True)
            fig.colorbar(im,ax=axes[row,on]);axes[row,on].axhline(1,color='white',ls='--',lw=.8)
            axes[row,on].set(xlabel='Reference depth / thickness',ylabel='Time / tD',title=f'{label}\nFeedback {"on" if on else "off"}')
    fig.suptitle(f'Computed film fields: g=0.25, De={de:g}; matched row color scales')
    save(fig,f'fields_De{de:g}')
fig,ax=plt.subplots(1,3,figsize=(14,4),constrained_layout=True);same=[]
for de in des:
    off=fields[de,0];on=fields[de,1];t=on['time'];sel=(t>.02)&(t<=1+1e-10)
    # common stepping schedule; explicitly interpolate off histories to on times
    soff=np.interp(t,off['time'],np.max(abs(off['stress']),axis=1));son=np.max(abs(on['stress']),axis=1)
    hoff=np.interp(t,off['time'],np.ptp(off['c'],axis=1));hon=np.ptp(on['c'],axis=1)
    sr=np.full_like(t,np.nan);hr=sr.copy();np.divide(soff-son,soff,out=sr,where=soff>1);np.divide(hoff-hon,hoff,out=hr,where=hoff>1e-6)
    ax[0].plot(t[sel],sr[sel]*100,label=f'De={de:g}');ax[1].plot(t[sel],hr[sel]*100,label=f'De={de:g}')
    i=np.argmin(abs(t-1));ax[2].plot(on['x'][i],on['flux_mech'][i],label=f'De={de:g}')
    for k in np.flatnonzero(sel):same.append(dict(De=de,t=float(t[k]),stress_reduction_pct=float(sr[k]*100),contrast_reduction_pct=float(hr[k]*100)))
ax[0].set(ylabel='Instantaneous max |stress| reduction (%)',xlabel='Time / tD');ax[1].set(ylabel='Instantaneous contrast reduction (%)',xlabel='Time / tD');ax[2].set(ylabel='Mechanical flux at t/tD=1',xlabel='Reference depth / thickness')
for a in ax:a.grid(alpha=.2);a.legend()
save(fig,'same_time_mechanism');write('same_time_metrics.csv',same)

# All model selection uses only the 320 preassigned training groups.
source=ROOT/'results'/'clo4_scan_v2'/'paired_effects.csv'
rows=[r for r in csv.DictReader(source.open(encoding='utf-8-sig')) if r['layer']=='base']
X=np.array([[(float(r['g'])-.25)/.55,(np.log10(float(r['De']))+1)/2] for r in rows])
Y=np.array([[float(r[k]) for k in ['H_reduction_pct','S_reduction_pct']] for r in rows])
train=np.array([r['split']=='train' for r in rows]);test=~train
assert train.sum()==320 and test.sum()==80 and len({tuple(x) for x in X})==400
def model(name):
    if name=='polynomial3':return make_pipeline(PolynomialFeatures(3),StandardScaler(),Ridge(alpha=1e-5))
    return GaussianProcessRegressor(kernel=Matern(length_scale=float(name.split('_')[1]),nu=2.5),alpha=1e-8,normalize_y=True,optimizer=None)
names=['polynomial3','matern_0.15','matern_0.3','matern_0.6','matern_1.0'];scores=[]
folds=list(KFold(5,shuffle=True,random_state=20261211).split(X[train]))
for name in names:
    errors=[]
    for tr,va in folds:
        m=model(name);m.fit(X[train][tr],Y[train][tr]);pred=m.predict(X[train][va]);scale=np.std(Y[train][tr],axis=0)
        errors.append(float(np.sqrt(np.mean(((pred-Y[train][va])/scale)**2))))
    scores.append(dict(model=name,training_cv_normalized_rmse=float(np.mean(errors))))
best=min(scores,key=lambda r:r['training_cv_normalized_rmse'])['model'];m=model(best);m.fit(X[train],Y[train]);pred=m.predict(X[test])
lin=LinearNDInterpolator(X[train],Y[train]);bp=lin(X[test]);missing=np.any(~np.isfinite(bp),axis=1)
bp[missing]=NearestNDInterpolator(X[train],Y[train])(X[test][missing])
write('training_cv.csv',scores);joblib.dump(m,OUT/'surrogate.joblib')
testrows=[r for r in rows if r['split']=='test'];metrics=[];predrows=[]
for method,pp in [('selected_surrogate',pred),('linear_interpolation_nearest_outside',bp)]:
    for region in ['all','global','valley']:
        mask=np.array([region=='all' or r['region']==region for r in testrows])
        for j,key in enumerate(['H_reduction_pct','S_reduction_pct']):
            err=pp[mask,j]-Y[test][mask,j]
            metrics.append(dict(method=method,region=region,target=key,n=int(mask.sum()),MAE_percentage_points=float(np.mean(abs(err))),RMSE_percentage_points=float(np.sqrt(np.mean(err**2))),max_error_percentage_points=float(np.max(abs(err))),R2=float(r2_score(Y[test][mask,j],pp[mask,j]))))
for i,r in enumerate(testrows):
    predrows.append(dict(g=r['g'],De=r['De'],region=r['region'],H_true=Y[test][i,0],H_pred=pred[i,0],S_true=Y[test][i,1],S_pred=pred[i,1],H_baseline=bp[i,0],S_baseline=bp[i,1],outside_training_hull=bool(missing[i])))
write('heldout_metrics.csv',metrics);write('heldout_predictions.csv',predrows)
fig,ax=plt.subplots(2,2,figsize=(10,8),constrained_layout=True)
for j,label in enumerate(['Concentration contrast reduction','Peak stress reduction']):
    truth=Y[test][:,j];ax[0,j].scatter(truth,pred[:,j],s=15);lo=min(truth.min(),pred[:,j].min());hi=max(truth.max(),pred[:,j].max());ax[0,j].plot([lo,hi],[lo,hi],'k--')
    ax[0,j].set(xlabel='Simulation (%)',ylabel='Held-out prediction (%)',title=label)
    # Points only: no invented continuous test-error field.
    im=ax[1,j].scatter(np.log10([float(r['De']) for r in testrows]),[float(r['g']) for r in testrows],c=abs(pred[:,j]-truth),s=35,cmap='magma');fig.colorbar(im,ax=ax[1,j],label='Absolute error (percentage points)')
    ax[1,j].set(xlabel='log10(De)',ylabel='g',title='Errors at 80 held-out parameter groups')
fig.suptitle(f'Train-only selection: {best}; independent parameter groups')
save(fig,'ml_holdout')
summary=dict(selected_model=best,train_groups=320,test_groups=80,cv_folds=5,interpolation_outside_hull=int(missing.sum()),
             dataset_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),test_used_for_model_selection=False,
             caveat='Preassigned computational holdout; outputs previously inspected in contour analysis. Not blind experimental validation.',metrics=metrics)
(OUT/'analysis_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2));print(json.dumps(metrics[:2],indent=2))

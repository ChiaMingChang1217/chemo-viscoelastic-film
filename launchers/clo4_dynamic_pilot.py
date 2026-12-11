"""Small-strain reduced clamped-film mechanism pilot, NOT calibrated PPy dynamics."""
from pathlib import Path
import csv, json, hashlib
import numpy as np
from scipy.sparse import diags, bmat, eye
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parents[1]/'results'/'clo4_dynamic_pilot'
OUT.mkdir(parents=True,exist_ok=True)
F=96485.33212; CV=2.4e8; XI=-.153; OM=49e-6; NU=.4
EQ=-XI*3*(1-NU)*F/OM
KT=F*F/CV; KE=2*EQ*OM*OM/(9*(1-NU)); KM=KT-KE
CS=CV*.1/F  # deliberately smaller than full calibration window

def operator(n,g,de,on):
    d=np.full(n,-2.); d[[0,-1]]=-1
    lap=diags([np.ones(n-1),d,np.ones(n-1)],[-1,0,1],format='csr')*n*n
    kb=KE*(1/g-1)
    a=(KM+KE+kb)/KT if on else KM/KT
    b=kb/KT if on else 0.
    ident=eye(n,format='csr')
    mat=bmat([[a*lap,-b*lap],[ident/de,-ident/de]],format='csr')
    return mat,a,b,kb

def run(n,g,de,on,save=False):
    mat,a,b,kb=operator(n,g,de,on)
    source=np.zeros(2*n); source[n-1]=n
    t1=np.linspace(0,1,201); t2=np.linspace(1,6,301)
    first=solve_ivp(lambda t,y:mat@y+source,[0,1],np.zeros(2*n),method='BDF',jac=mat,t_eval=t1,rtol=2e-9,atol=1e-11)
    second=solve_ivp(lambda t,y:mat@y,[1,6],first.y[:,-1],method='BDF',jac=mat,t_eval=t2,rtol=2e-9,atol=1e-11)
    if not(first.success and second.success): raise RuntimeError('Integrator failed')
    time=np.r_[t1,t2[1:]]; y=np.c_[first.y,second.y[:,1:]]
    c,v=y[:n],y[n:]; mu=a*c-b*v
    stress=-EQ*OM*CS/(3*(1-NU))*(c+(1/g-1)*(c-v))
    energy=np.mean(.5*(KM+KE)*c*c+.5*kb*(c-v)**2,axis=0)*CS*CS
    mix=(KM/KT)*c; mech=mu-mix
    # Positive flux points from substrate x=0 towards electrolyte x=1.
    jmix=-np.diff(mix,axis=0)*n; jmech=-np.diff(mech,axis=0)*n
    diss=(np.sum(np.diff(mu,axis=0)**2,axis=0)*n*KT+np.mean(kb*(c-v)**2/de,axis=0))*CS*CS
    masserr=float(np.max(abs(np.mean(c,axis=0)-np.minimum(time,1))))
    result=dict(g=g,De=de,feedback=bool(on),cells=n,
        peak_abs_stress_Pa=float(np.max(abs(stress[:,:201]))),
        endpoint_contrast_mol_m3=float(np.ptp(c[:,200])*CS),
        rest_end_abs_stress_Pa=float(np.max(abs(stress[:,-1]))),
        max_increment_mol_m3=float(np.max(c)*CS),mass_error_normalized=masserr,
        rest_energy_max_increase_J_m3=float(np.max(np.diff(energy[200:]))),
        min_dissipation_per_tD=float(np.min(diss)))
    if save:
        stem=f'g{g:g}_De{de:g}_on{int(on)}'
        np.savez_compressed(OUT/(stem+'_fields.npz'),x=(np.arange(n)+.5)/n,time=time,c_increment=c*CS,
                            memory_increment=v*CS,stress_Pa=stress,mu_J_mol=mu*KT*CS,
                            flux_mix_normalized=jmix,flux_mech_normalized=jmech)
        rows=[dict(time_over_tD=float(time[i]),mean_increment_mol_m3=float(np.mean(c[:,i])*CS),
                   contrast_mol_m3=float(np.ptp(c[:,i])*CS),max_abs_stress_Pa=float(np.max(abs(stress[:,i]))),
                   energy_J_m3=float(energy[i]),dissipation_J_m3_per_tD=float(diss[i])) for i in range(len(time))]
        write(stem+'_history.csv',rows)
    return result,(time,c,stress,energy,jmix,jmech)

def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

results=[]; pairs=[]; traces={}
cases=[(g,de) for g in [.25,.5,.8] for de in [.1,1,10]]+[(1.,1.)]
for i,(g,de) in enumerate(cases):
    pair={}
    for on in [False,True]:
        r,data=run(80,g,de,on,True);results.append(r);pair[on]=r
        if g==.5 and de==1: traces[on]=data
    pairs.append(dict(g=g,De=de,H_reduction_pct=100*(1-pair[True]['endpoint_contrast_mol_m3']/pair[False]['endpoint_contrast_mol_m3']),
                      S_reduction_pct=100*(1-pair[True]['peak_abs_stress_Pa']/pair[False]['peak_abs_stress_Pa'])))
    print(f'Pilot {i+1}/{len(cases)} complete',flush=True)
write('case_summary.csv',results);write('paired_effects.csv',pairs)

# Verification independent of driven pilot: known continuum cosine decay.
n=80; mat,_,_,_=operator(n,1.,1.,True)
x=(np.arange(n)+.5)/n; initial=np.r_[1+.1*np.cos(np.pi*x),np.zeros(n)]
sol=solve_ivp(lambda t,y:mat@y,[0,.1],initial,method='BDF',jac=mat,rtol=1e-10,atol=1e-12)
exact=1+.1*np.cos(np.pi*x)*np.exp(-np.pi**2*.1)
cos_error=float(np.max(abs(sol.y[:n,-1]-exact)))
# Uniform held concentration: branch stress relaxes exponentially.
mat,_,_,_=operator(4,.5,.7,True)
sol=solve_ivp(lambda t,y:mat@y,[0,2],np.r_[np.ones(4),np.zeros(4)],method='BDF',jac=mat,rtol=1e-10,atol=1e-12)
relax_error=float(np.max(abs(sol.y[4:,-1]-(1-np.exp(-2/.7)))))
ref=[]
for n in [40,80,160]:
    rr={on:run(n,.5,1,on)[0] for on in [False,True]}
    ref.append(dict(cells=n,H=rr[True]['endpoint_contrast_mol_m3'],S=rr[True]['peak_abs_stress_Pa'],
                    H_reduction_pct=100*(1-rr[True]['endpoint_contrast_mol_m3']/rr[False]['endpoint_contrast_mol_m3'])))
write('mesh_check.csv',ref)
checks=dict(mass=max(r['mass_error_normalized'] for r in results)<1e-7,
    rest_energy_on=all(r['rest_energy_max_increase_J_m3']<1e-5 for r in results if r['feedback']),
    nonnegative_dissipation_on=all(r['min_dissipation_per_tD']>=-1e-8 for r in results if r['feedback']),
    within_increment_window=max(r['max_increment_mol_m3'] for r in results)<CV*.4/F,
    cosine_decay=cos_error<1e-5,uniform_relaxation=relax_error<1e-8,
    paired_effect_mesh_abs_percentage_points=abs(ref[-1]['H_reduction_pct']-ref[-2]['H_reduction_pct'])<.02)
summary=dict(status='REDUCED_SMALL_STRAIN_MECHANISM_PILOT_NOT_MATERIAL_VALIDATION',checks=checks,
             cosine_error=cos_error,relaxation_error=relax_error,assumed_Einf_Pa=EQ,
             concentration_scale_mol_m3=CS,Kmix=KM,Keq=KE,Ktotal=KT,
             refinement=ref,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(OUT/'checks.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
fig,axs=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
for on,data in traces.items():
    t,c,s,en,jm,jv=data;lab='Feedback on' if on else 'Feedback off'
    axs[0,0].plot(t,np.max(abs(s),axis=0)/1e6,label=lab)
    axs[0,1].plot(t,np.ptp(c,axis=0)*CS,label=lab)
axs[0,0].set(xlabel='Time / tD',ylabel='Maximum |stress| (MPa)',title='(a) g=0.5, De=1')
axs[0,1].set(xlabel='Time / tD',ylabel='Concentration contrast (mol/m³)',title='(b) Charging ends at t/tD=1')
for g in [.25,.5,.8]:
    pp=[p for p in pairs if p['g']==g]
    axs[1,0].semilogx([p['De'] for p in pp],[p['H_reduction_pct'] for p in pp],'o-',label=f'g={g}')
axs[1,0].set(xlabel='De = relaxation time / tD',ylabel='Endpoint contrast reduction (%)',title='(c) Conditional parameter sensitivity')
t,c,s,en,jm,jv=traces[True];xx=np.arange(1,80)/80
axs[1,1].plot(xx,jm[:,200],label='Mixing')
axs[1,1].plot(xx,jv[:,200],label='Mechanical')
axs[1,1].plot(xx,jm[:,200]+jv[:,200],'--',label='Total')
axs[1,1].set(xlabel='Depth / thickness (substrate → electrolyte)',ylabel='Flux / imposed inward-flux magnitude',title='(d) Internal flux at charging endpoint')
for ax in axs.flat: ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('Reduced PPy-inspired film pilot: assumed relaxation, no calibrated time axis')
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'dynamic_pilot.{ext}',dpi=200)
plt.close(fig)
print(json.dumps(summary,indent=2))
if not all(checks.values()): raise SystemExit('Check failed; inspect checks.json')

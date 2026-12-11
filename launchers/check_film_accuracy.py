"""Local mesh/tolerance and semidiscrete thermodynamic checks; no mass scan."""
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix
from clo4_finite_film import constit,E,KM,KT,CV,F,OM,NU
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv,json,hashlib
OUT=Path(__file__).resolve().parents[1]/'results'/'clo4_film_accuracy'
OUT.mkdir(parents=True,exist_ok=True)
CS=CV*.1/F

def run(n,on,rtol,cap):
    g=.5;de=1.
    def quantities(y):
        c,a,b=np.split(y[:3*n],3)
        l,s,mech,en,ad,bd,res=constit(c*CS,a,b,g)
        u=(KM*c*CS+mech)/(KT*CS)
        active=u if on else KM/KT*c
        mob=.5*(l[:-1]**-2+l[1:]**-2)
        tn=((1-NU)*ad+2*NU*bd)/((1+NU)*(1-2*NU))
        tt=(NU*ad+bd)/((1+NU)*(1-2*NU))
        vd=E*(1/g-1)*(1+OM*c*CS)*(tn*ad+2*tt*bd)/de/(KT*CS*CS)
        diff=np.sum(mob*np.diff(u,axis=0)*np.diff(active,axis=0),axis=0)*n
        return c,l,s,u,active,en,ad,bd,mob,np.mean(vd,axis=0)+diff,res
    def rhs(t,y,charge):
        c,l,s,u,active,en,ad,bd,mob,diss,res=quantities(y)
        flux=np.zeros(n+1);flux[1:n]=-mob*np.diff(active)*n;flux[-1]=-float(charge)
        return np.r_[-np.diff(flux)*n,ad/de,bd/de,float(charge)*u[-1],diss]
    # Local concentration stencil; two accumulated integrals depend on all cells.
    pattern=lil_matrix((3*n+2,3*n+2),dtype=int)
    for i in range(n):
        for j in range(max(0,i-1),min(n,i+2)):
            for k in range(3):pattern[i,j+k*n]=1
        for k in range(3):
            pattern[n+i,i+k*n]=1;pattern[2*n+i,i+k*n]=1
    pattern[3*n:,:3*n]=1
    sols=[];y=np.zeros(3*n+2)
    for lo,hi,charging in [(0,1,True),(1,6,False)]:
        sol=solve_ivp(lambda t,y:rhs(t,y,charging),(lo,hi),y,method='BDF',rtol=rtol,
                      atol=rtol*1e-4,max_step=cap,jac_sparsity=pattern.tocsr(),dense_output=True)
        if not sol.success:raise RuntimeError(sol.message)
        sols.append(sol);y=sol.y[:,-1]
    time=np.r_[np.linspace(0,1,1001),np.linspace(1,6,501)[1:]]
    yy=np.c_[sols[0].sol(time[:1001]),sols[1].sol(time[1001:])]
    cc,ll,ss,uu,ac,en,ad,bd,mob,diss,res=quantities(yy)
    energy=np.mean(en,axis=0)/(KT*CS*CS)
    balance=energy-yy[-2]+yy[-1]
    # Endpoint metrics remain cell-centred, consistently across refinements.
    row=dict(n=n,on=on,rtol=rtol,max_step=cap,H=float(np.ptp(cc[:,1000])*CS),
        S=float(np.max(abs(ss[:,:1001]))),
        sampled_peak_time=float(time[np.argmax(np.max(abs(ss[:,:1001]),axis=0))]),
        mass_error=float(np.max(abs(np.mean(cc,axis=0)-np.minimum(time,1)))),
        energy_balance_relative=float(np.max(abs(balance))/max(np.max(abs(yy[-2])),1e-30)),
        traction_error_Pa=float(np.max(abs(res))),nsteps=sum(len(s.t) for s in sols))
    stem=f'n{n}_on{int(on)}_tol{rtol:g}_cap{cap:g}'
    with (OUT/(stem+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['t_over_tD','H_mol_m3','max_stress_Pa','energy_J_m3','boundary_work_J_m3','integrated_internal_loss_J_m3','balance_J_m3'])
        w.writerows(zip(time,np.ptp(cc,axis=0)*CS,np.max(abs(ss),axis=0),energy*KT*CS*CS,yy[-2]*KT*CS*CS,yy[-1]*KT*CS*CS,balance*KT*CS*CS))
    np.savez_compressed(OUT/(stem+'.npz'),t=time,x=(np.arange(n)+.5)/n,state=yy,stretch=ll,stress=ss)
    print(stem,flush=True)
    return row,(time,balance,energy,yy[-2],yy[-1])

rows=[];mesh=[];traces=None
for n in [24,48,96]:
    pair={}
    for on in [False,True]:
        r,trace=run(n,on,2e-8,.025);rows.append(r);pair[on]=r
        if on and n==96:traces=trace
    mesh.append(dict(n=n,H=pair[True]['H'],S=pair[True]['S'],
        H_reduction_pct=100*(1-pair[True]['H']/pair[False]['H']),
        S_reduction_pct=100*(1-pair[True]['S']/pair[False]['S'])))
temporal=[next(r for r in rows if r['n']==48 and r['on'])]
for tol,cap in [(2e-7,.05),(2e-9,.0125)]:
    r,_=run(48,True,tol,cap);rows.append(r);temporal.append(r)
temporal.sort(key=lambda r:r['rtol'],reverse=True)
href=temporal[-1]['H'];sref=temporal[-1]['S']
dh=abs(mesh[-1]['H']/mesh[-2]['H']-1);ds=abs(mesh[-1]['S']/mesh[-2]['S']-1)
checks=dict(mass=all(r['mass_error']<1e-6 for r in rows),traction=all(r['traction_error_Pa']<.01 for r in rows),
    coupled_energy_balance=all(r['energy_balance_relative']<1e-5 for r in rows if r['on']),
    mesh_H_under_2pct=dh<.02,mesh_S_under_1pct=ds<.01,
    paired_H_under_0p02_percentage_points=abs(mesh[-1]['H_reduction_pct']-mesh[-2]['H_reduction_pct'])<.02,
    paired_S_under_0p02_percentage_points=abs(mesh[-1]['S_reduction_pct']-mesh[-2]['S_reduction_pct'])<.02,
    temporal_H_under_0p01pct=abs(temporal[1]['H']/href-1)<1e-4,
    temporal_S_under_0p01pct=abs(temporal[1]['S']/sref-1)<1e-4)
for name,data in [('runs.csv',rows),('mesh.csv',mesh),('temporal.csv',temporal)]:
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
summary=dict(checks=checks,mesh_H_relative_change=dh,mesh_S_relative_change=ds,
    max_coupled_energy_relative=max(r['energy_balance_relative'] for r in rows if r['on']),
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    constitutive_sha256=hashlib.sha256((Path(__file__).parent/'clo4_finite_film.py').read_bytes()).hexdigest())
(OUT/'checks.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
fig,ax=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
ax[0].plot([r['n'] for r in mesh],[r['H_reduction_pct'] for r in mesh],'o-')
ax[0].set(xlabel='Cells',ylabel='Concentration contrast reduction (%)',title='(a) Paired feedback effect')
ax[1].loglog([r['rtol'] for r in temporal[:-1]],[max(abs(r['S']/sref-1),1e-14) for r in temporal[:-1]],'o-')
ax[1].set(xlabel='BDF relative tolerance',ylabel='Peak stress relative difference',title='(b) Relative to tightest run')
t,bal,en,work,loss=traces
ax[2].plot(t,en,label='Stored energy');ax[2].plot(t,work-loss,'--',label='Work minus loss')
ax[2].set(xlabel='Time / tD',ylabel='Energy / (Ktotal Cscale²)',title='(c) Coupled energy balance')
ax[2].legend()
for a in ax:a.grid(alpha=.2)
fig.suptitle('Finite-film local accuracy checks: g=0.5, De=1, amplitude=1')
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'accuracy.{ext}',dpi=200)
print(json.dumps(summary,indent=2))
if not all(checks.values()):raise SystemExit('Accuracy check failed')

"""Finite-deformation diagonal film bridge. Small local verification only."""
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags,bmat,eye
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json,csv,hashlib

OUT=Path(__file__).resolve().parents[1]/'results'/'clo4_finite_film_bridge'
OUT.mkdir(parents=True,exist_ok=True)
F=96485.33212;CV=2.4e8;OM=49e-6;NU=.4
E=-(-.153)*3*(1-NU)*F/OM; KT=F*F/CV
KE=2*E*OM*OM/(9*(1-NU));KM=KT-KE
m=1/(2*(1+NU));la=NU/((1+NU)*(1-2*NU))

def constit(c,a,b,g):
    js=1+OM*c;s=js**(1/3);eb=E*(1/g-1)
    l=s.copy()
    def branch(l,a,b):
        r=l/s*np.exp(-a);t=1/s*np.exp(-b);logj=np.log(r*t*t)
        tn=m*(r*r-1)+la*logj;tt=m*(t*t-1)+la*logj
        w=m/2*(r*r+2*t*t-3)-m*logj+la/2*logj**2
        return tn,tt,w,r
    for _ in range(18):
        tn,tt,w,r=branch(l,0,0);vn,vt,vw,vr=branch(l,a,b)
        res=E*tn+eb*vn;der=(E*(2*m*r*r+la)+eb*(2*m*vr*vr+la))/l
        dl=res/der;l-=dl
        if np.max(abs(dl))<2e-14:break
    tn,tt,w,r=branch(l,0,0);vn,vt,vw,vr=branch(l,a,b)
    stress=js/l*(E*tt+eb*vt)
    mun=OM*(E*(w-(tn+2*tt)/3)+eb*(vw-(vn+2*vt)/3))
    energy=.5*KM*c*c+js*(E*w+eb*vw)
    return l,stress,mun,energy,vn-2*NU*vt,vt-NU*(vn+vt),js/l*(E*tn+eb*vn)

def solve(n,amp,g=.5,de=1,on=True):
    cs=CV*.1/F*amp
    def rhs(t,y,charging):
        c,a,b=np.split(y,3);l,s,mu,en,ad,bd,res=constit(c*cs,a,b,g)
        pot=(KM*c*cs+(mu if on else 0))/(KT*cs)
        flux=np.zeros(n+1)
        mobility=.5*(l[:-1]**-2+l[1:]**-2)
        flux[1:n]=-mobility*np.diff(pot)*n
        flux[n]=-float(charging)
        return np.r_[-np.diff(flux)*n,ad/de,bd/de]
    t1=np.linspace(0,1,101);t2=np.linspace(1,6,201)
    p=solve_ivp(lambda t,y:rhs(t,y,True),[0,1],np.zeros(3*n),method='BDF',rtol=2e-7,atol=2e-11,t_eval=t1)
    q=solve_ivp(lambda t,y:rhs(t,y,False),[1,6],p.y[:,-1],method='BDF',rtol=2e-7,atol=2e-11,t_eval=t2)
    if not(p.success and q.success):raise RuntimeError('Integration failed')
    t=np.r_[t1,t2[1:]];y=np.c_[p.y,q.y[:,1:]];c,a,b=np.split(y,3)
    l,s,mu,en,ad,bd,res=constit(c*cs,a,b,g)
    # Reference reduced linear system, matching cells and observation times.
    diag=np.full(n,-2.);diag[[0,-1]]=-1
    lap=diags([np.ones(n-1),diag,np.ones(n-1)],[-1,0,1],format='csr')*n*n
    kb=KE*(1/g-1);aa=(KM+KE+kb)/KT if on else KM/KT;bb=kb/KT if on else 0.
    ident=eye(n);mat=bmat([[aa*lap,-bb*lap],[ident/de,-ident/de]],format='csr')
    source=np.zeros(2*n);source[n-1]=n
    r=solve_ivp(lambda t,y:mat@y+source,[0,1],np.zeros(2*n),method='BDF',jac=mat,rtol=1e-10,atol=1e-12,t_eval=t1)
    z=solve_ivp(lambda t,y:mat@y,[1,6],r.y[:,-1],method='BDF',jac=mat,rtol=1e-10,atol=1e-12,t_eval=t2)
    lin=np.c_[r.y,z.y[:,1:]];cl,v=np.split(lin,2)
    sl=-E*OM*cs/(3*(1-NU))*(cl+(1/g-1)*(cl-v))
    diss=E*(1/g-1)*(1+OM*c*cs)*( (((1-NU)*ad+2*NU*bd)/((1+NU)*(1-2*NU)))*ad +2*((NU*ad+bd)/((1+NU)*(1-2*NU)))*bd )/de
    # Equivalent compliance inversion above; evaluate sign independent of energy slope.
    stem=f'n{n}_amp{amp:g}_g{g:g}_on{int(on)}'
    np.savez_compressed(OUT/(stem+'.npz'),t=t,x=(np.arange(n)+.5)/n,c=c*cs,a=a,b=b,
                        stretch=l,stress=s,mu_mech=mu,energy=en,c_linear=cl*cs,stress_linear=sl)
    row=dict(case=stem,amp=amp,g=g,on=on,cells=n,
        concentration_error_normalized=float(np.max(abs(c-cl))),
        stress_error_normalized=float(np.max(abs(s-sl))/np.max(abs(sl))),
        endpoint_H=float(np.ptp(c[:,100])*cs),peak_stress=float(np.max(abs(s[:,:101]))),
        mass_error=float(np.max(abs(np.mean(c,axis=0)-np.minimum(t,1)))),
        normal_traction_Pa=float(np.max(abs(res))),min_stretch=float(np.min(l)),
        min_visc_diss=float(np.min(diss)),rest_energy_increase=float(np.max(np.diff(np.mean(en,axis=0)[100:]))))
    return row,(t,c,s,cl,sl)

def main():
    rows=[];traces={}
    for amp in [1,.1,.01]:
        for on in [False,True]:
            row,data=solve(24,amp,on=on);rows.append(row)
            if on:traces[amp]=data
            print(row['case'],flush=True)
    row,_=solve(24,.01,g=1);rows.append(row)
    with (OUT/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    checks=dict(mass=all(r['mass_error']<1e-6 for r in rows),normal_traction=all(r['normal_traction_Pa']<.01 for r in rows),
        positive_stretch=all(r['min_stretch']>0 for r in rows),nonnegative_viscous_diss=all(r['min_visc_diss']>=-1e-8 for r in rows),
        rest_energy=all(r['rest_energy_increase']<1e-5 for r in rows if r['on']),
        small_strain_stress=all(r['stress_error_normalized']<.001 for r in rows if r['amp']==.01),
        small_strain_concentration=all(r['concentration_error_normalized']<.001 for r in rows if r['amp']==.01))
    for on in [False,True]:
        group=[r for r in rows if r['on']==on and r['g']==.5]
        checks[f'convergence_on{on}']=all(group[i+1]['stress_error_normalized']<group[i]['stress_error_normalized'] for i in range(2))
    (OUT/'checks.json').write_text(json.dumps(dict(checks=checks,rows=rows,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2),encoding='utf-8')
    fig,ax=plt.subplots(1,2,figsize=(11,4.6),constrained_layout=True)
    t,c,s,cl,sl=traces[1]
    ax[0].plot(t,np.max(abs(s),axis=0)/1e6,label='Finite deformation')
    ax[0].plot(t,np.max(abs(sl),axis=0)/1e6,'--',label='Reduced small strain')
    ax[0].set(xlabel='Time / tD',ylabel='Maximum |stress| (MPa)',title='(a) Conditional film response, g=0.5, De=1')
    for on in [False,True]:
        rr=[r for r in rows if r['g']==.5 and r['on']==on]
        ax[1].loglog([r['amp'] for r in rr],[r['stress_error_normalized'] for r in rr],'o-',label=f'Feedback {"on" if on else "off"}')
    ax[1].set(xlabel='Charge amplitude factor',ylabel='Normalized full-history stress error',title='(b) Approach to small-strain limit')
    for aa in ax:aa.grid(alpha=.2);aa.legend()
    fig.suptitle('Finite-deformation film bridge: numerical verification, not material validation')
    for ext in ['png','svg','pdf']:fig.savefig(OUT/f'finite_bridge.{ext}',dpi=200)
    print(json.dumps(checks,indent=2))
    if not all(checks.values()):raise SystemExit('Verification failed')

if __name__ == "__main__":
    main()

"""Monolithic FEniCSx finite-film bridge; dimensionless time and charge increments."""
from pathlib import Path
import numpy as np
import ufl,basix.ufl,dolfinx,json,csv,argparse,hashlib
from dolfinx import fem,mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
F=96485.33212;CV=2.4e8;CS=CV*.1/F;OM=49e-6;NU=.4
E=.153*3*(1-NU)*F/OM;KT=F*F/CV;KE=2*E*OM*OM/(9*(1-NU));KM=KT-KE
ROOT=Path(__file__).resolve().parents[1]

def run(n,dtmax,on,g=.5,de=1.):
    if not (0<g<=1 and de>0 and n>=4 and dtmax>0): raise ValueError("Invalid parameters")
    domain=mesh.create_interval(MPI.COMM_WORLD,n,[0.,1.])
    els=[basix.ufl.element('Lagrange','interval',d) for d in [2,1,1]]+[basix.ufl.element('DG','interval',1) for _ in range(2)]
    V=fem.functionspace(domain,basix.ufl.mixed_element(els));state=fem.Function(V);old=fem.Function(V)
    w,c,eta,a,b=ufl.split(state);_,co,_,ao,bo=ufl.split(old)
    vw,h,q,va,vb=ufl.TestFunctions(V)
    c=ufl.variable(c);stretch=ufl.variable(1+w.dx(0));js=1+OM*CS*c
    m=1/(2*(1+NU));la=NU/((1+NU)*(1-2*NU))
    def branch(r,t):
        lj=ufl.ln(r*t*t)
        return m/2*(r*r+2*t*t-3)-m*lj+la/2*lj**2
    sr=stretch/js**(1/3);st=1/js**(1/3);er=sr/ufl.exp(a);et=st/ufl.exp(b)
    ratio=fem.Constant(domain,float(1/g-1))
    tau=fem.Constant(domain,float(de))
    psi=js*(branch(sr,st)+ratio*branch(er,et))
    pr=ufl.diff(psi,stretch);mech=E/(KT*CS*CS)*ufl.diff(psi,c)
    tn=m*(er*er-1)+la*ufl.ln(er*et*et);tt=m*(et*et-1)+la*ufl.ln(er*et*et)
    ad=(tn-2*NU*tt)/tau;bd=(tt-NU*(tn+tt))/tau
    dt=fem.Constant(domain,1.);flux=fem.Constant(domain,1.)
    dx=ufl.Measure('dx',domain=domain,metadata={'quadrature_degree':8})
    right=mesh.locate_entities_boundary(domain,0,lambda x:np.isclose(x[0],1))
    tags=mesh.meshtags(domain,0,right,np.ones(len(right),dtype=np.int32));ds=ufl.Measure('ds',domain=domain,subdomain_data=tags)
    residual=(pr*vw.dx(0)+(c-co)*h+dt/stretch**2*eta.dx(0)*h.dx(0)
              +(eta-KM/KT*c-(mech if on else 0*c))*q
              +(a-ao-dt*ad)*va+2*(b-bo-dt*bd)*vb)*dx-dt*flux*h*ds(1)
    W,_=V.sub(0).collapse();zero=fem.Function(W)
    left=mesh.locate_entities_boundary(domain,0,lambda x:np.isclose(x[0],0))
    bc=fem.dirichletbc(zero,fem.locate_dofs_topological((V.sub(0),W),0,left),V.sub(0))
    problem=NonlinearProblem(residual,state,bcs=[bc],petsc_options_prefix='clo4film_',
        petsc_options={'snes_type':'newtonls','snes_rtol':1e-10,'snes_atol':1e-12,'snes_max_it':35,'ksp_type':'preonly','pc_type':'lu'})
    eqt=m*(st*st-1)+la*ufl.ln(sr*st*st)
    stress=E*js/stretch*(eqt+ratio*tt)
    expressions=dict(x=ufl.SpatialCoordinate(domain)[0],c=c*CS,stress=stress,stretch=stretch,
        a=a,b=b,mu_mech=mech*KT*CS,normal_stress=E*pr,
        flux_mix=-stretch**-2*KM/KT*c.dx(0),flux_mech=-stretch**-2*(eta-KM/KT*c).dx(0))
    cells=np.arange(n,dtype=np.int32)
    ex={k:fem.Expression(v,np.array([[.5]])) for k,v in expressions.items()}
    massform=fem.form(c*dx);energyform=fem.form((E*psi+.5*KM*(CS*c)**2)*dx)
    powerform=fem.form(KT*CS*CS*flux*eta*ds(1))
    diffform=fem.form(KT*CS*CS/stretch**2*eta.dx(0)**2*dx)
    viscform=fem.form(E*js*ratio*(tn*ad+2*tt*bd)*dx)
    out=ROOT/'results'/'fenics_film_energy'/f'n{n}_dt{dtmax:g}_g{g:g}_De{de:g}_on{int(on)}';out.mkdir(parents=True,exist_ok=True)
    rows=[];profiles=[];time=0.;k=0;work=0.;loss=0.
    def record(step=0.):
        nonlocal work,loss
        power=float(fem.assemble_scalar(powerform));diff=float(fem.assemble_scalar(diffform));visc=float(fem.assemble_scalar(viscform))
        work+=step*power;loss+=step*(diff+visc)
        prof={k:e.eval(domain,cells).reshape(-1) for k,e in ex.items()};idx=np.argsort(prof['x'])
        prof={k:v[idx] for k,v in prof.items()}
        rows.append(dict(time=time,H=float(np.ptp(prof['c'])),S=float(np.max(abs(prof['stress']))),
            mass=float(fem.assemble_scalar(massform)),energy=float(fem.assemble_scalar(energyform)),
            boundary_work=work,integrated_dissipation=loss,power=power,diffusion_diss=diff,viscous_diss=visc,
            normal_traction=float(np.max(abs(prof['normal_stress']))),min_stretch=float(np.min(prof['stretch']))))
        profiles.append(prof)
    record()
    for end,charge in [(1.,1.),(6.,0.)]:
        flux.value=charge;start=time
        while time<end-1e-12:
            cap=min(dtmax,de/20)
            step=min(cap,max(cap/16,.2*(time-start)),end-time)
            dt.value=step;old.x.array[:]=state.x.array
            problem.solve()
            if problem.solver.getConvergedReason()<=0:raise RuntimeError('SNES failed')
            time=min(end,time+step);record(step);k+=1
            if rows[-1]["min_stretch"]<=0 or not np.isfinite(rows[-1]["energy"]):raise RuntimeError("Inadmissible state")
        print(f'n={n} dt={dtmax} on={on} t={time:g} steps={k}',flush=True)
    with (out/'history.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    np.savez_compressed(out/'fields.npz',time=np.array([r['time'] for r in rows]),**{key:np.array([p[key] for p in profiles]) for key in profiles[0]})
    summary=dict(n=n,dtmax=dtmax,on=on,g=g,De=de,steps=k,dolfinx=dolfinx.__version__,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        energy_balance_relative=max(abs(r["energy"]-rows[0]["energy"]-r["boundary_work"]+r["integrated_dissipation"]) for r in rows)/max(abs(work),1e-30),
        energy_balance_applicable=on,
        rest_energy_max_increase=max(rows[i]["energy"]-rows[i-1]["energy"] for i in range(1,len(rows)) if rows[i-1]["time"]>=1-1e-12),
        min_diffusion_diss=min(r["diffusion_diss"] for r in rows),min_viscous_diss=min(r["viscous_diss"] for r in rows),
        mass_error=max(abs(r['mass']-min(r['time'],1)) for r in rows),
        normal_traction=max(r['normal_traction'] for r in rows),
        min_stretch=min(r['min_stretch'] for r in rows),
        H=next(r['H'] for r in rows if abs(r['time']-1)<1e-10),
        S=max(r['S'] for r in rows if r['time']<=1+1e-10))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cells',type=int,default=24);p.add_argument('--dt',type=float,default=.02);p.add_argument('--off',action='store_true');p.add_argument('--g',type=float,default=.5);p.add_argument('--de',type=float,default=1.);args=p.parse_args()
    if MPI.COMM_WORLD.size!=1:raise RuntimeError('Serial verification only')
    run(args.cells,args.dt,not args.off,args.g,args.de)

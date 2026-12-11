"""Bounded, resumable paired scan. Never launch on import."""
from pathlib import Path
import argparse,concurrent.futures,csv,hashlib,json,os,subprocess,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SOLVER=Path(__file__).with_name('fenics_film_energy.py')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,data):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2),encoding='utf-8');tmp.replace(p)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['plan','smoke','scan','status'],default='plan');ap.add_argument('--workers',type=int,default=4);args=ap.parse_args()
    if not 1<=args.workers<=16:raise SystemExit('Workers must be 1..16')
    batch=ROOT/'results'/('clo4_scan_v2_smoke' if args.mode=='smoke' else 'clo4_scan_v2');batch.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261211)
    points=[]
    def lhs(count,glo,ghi,dlo,dhi,region):
        u=(np.arange(count)+rng.random(count))/count
        v=(rng.permutation(count)+rng.random(count))/count
        for i in range(count):
            points.append(dict(g=float(f"{glo+(ghi-glo)*u[i]:.6g}"),de=float(f"{10**(np.log10(dlo)+(np.log10(dhi)-np.log10(dlo))*v[i]):.6g}"),region=region,split='test' if i%5==0 else 'train'))
    lhs(300,.25,.8,.1,10,'global')
    lhs(100,.25,.45,.15,.7,'valley')
    assert len({(p['g'],p['de']) for p in points})==400
    old={(round(.25+.55*i/8,6),round(10**(-1+2*j/8),6)) for i in range(9) for j in range(9)}
    assert not any((p['g'],p['de']) in old for p in points)
    jobs=[]
    def add(p,layer,n,dt):
        for on in [False,True]:
            jobs.append(dict(id=f"{layer}_g{p['g']:g}_De{p['de']:g}_on{int(on)}",**p,on=on,n=n,dt=dt,layer=layer))
    if args.mode=='smoke':add(dict(g=.5,de=1.,region='smoke',split='exclude'),'smoke',24,.005)
    else:
        for p in points:add(p,'base',96,.0025)
        selected=[]
        targets=[(.25,.1),(.25,10),(.8,.1),(.8,10),(.525,1),(.25,.2),(.25,.316228),(.25,.5),(.35,.316228),(.45,.316228)]
        for g,de in targets:
            pool=[p for p in points if p not in selected]
            pick=min(pool,key=lambda p:((p['g']-g)/.55)**2+((np.log10(p['de'])-np.log10(de))/2)**2)
            selected.append(pick);add(pick,'refine',192,.00125)
    manifest=dict(solver_sha256=digest(SOLVER),runner_sha256=digest(Path(__file__)),jobs=jobs)
    manifestpath=batch/'manifest.json'
    if manifestpath.exists() and json.loads(manifestpath.read_text())!=manifest:raise SystemExit('Source or plan changed; use a new batch version, do not mix results.')
    if not manifestpath.exists():atomic(manifestpath,manifest)
    def output(j):return ROOT/'results'/'fenics_film_energy'/f"n{j['n']}_dt{j['dt']:g}_g{j['g']:g}_De{j['de']:g}_on{int(j['on'])}"
    def valid(j):
        p=output(j)
        try:
            s=json.loads((p/'summary.json').read_text())
            return (s['source_sha256']==manifest['solver_sha256'] and all((p/x).exists() for x in ['fields.npz','history.csv'])
                    and s['n']==j['n'] and s['g']==j['g'] and s['De']==j['de'] and s['on']==j['on'] and s['dtmax']==j['dt'])
        except (OSError,ValueError,KeyError):return False
    if args.mode in ['plan','status']:
        print(json.dumps(dict(total=len(jobs),completed=sum(valid(j) for j in jobs),base_cases=sum(j["layer"]=="base" for j in jobs),refinement_cases=sum(j["layer"]=="refine" for j in jobs),workers=args.workers,folder=str(batch)),indent=2));return
    gate=ROOT/'results'/'fenics_film_energy'/'checks.json'
    checks=json.loads(gate.read_text())
    if not all(checks['checks'].values()) or checks['source_hashes']!=[manifest['solver_sha256']]:raise SystemExit('Energy verification gate missing, failed or stale')
    lock=batch/'RUNNING.lock'
    try:handle=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise SystemExit('Batch locked. Check running processes before removing a stale RUNNING.lock.')
    os.write(handle,str(os.getpid()).encode());os.close(handle)
    start=time.monotonic();failed=[];pending=[j for j in jobs if not valid(j)];done=len(jobs)-len(pending)
    print(f'PROGRESS {done}/{len(jobs)} | cached={done}',flush=True)
    def work(j):
        log=batch/(j['id']+'.log');cmd=[sys.executable,str(SOLVER),'--cells',str(j['n']),'--dt',str(j['dt']),'--g',str(j['g']),'--de',str(j['de'])]
        if not j['on']:cmd.append('--off')
        atomic(batch/(j['id']+'.status.json'),dict(status='RUNNING',job=j))
        with log.open('w') as f:
            r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
        ok=r.returncode==0 and valid(j)
        atomic(batch/(j['id']+'.status.json'),dict(status='COMPLETED' if ok else 'FAILED',exit_code=r.returncode,job=j,log=str(log)))
        return j,ok
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(work,j) for j in pending]
            for f in concurrent.futures.as_completed(futures):
                j,ok=f.result();done+=1
                if not ok:failed.append(j['id'])
                elapsed=time.monotonic()-start;finished=done-(len(jobs)-len(pending));eta=elapsed/max(finished,1)*(len(jobs)-done)
                print(f'PROGRESS {done}/{len(jobs)} | failed={len(failed)} | ETA {eta/60:.1f} min | {j["id"]}',flush=True)
        rows=[]
        for j in jobs:
            if valid(j):
                s=json.loads((output(j)/'summary.json').read_text());rows.append({**j,**s})
        def write(name,rr):
            if rr:
                with (batch/name).open('w',encoding='utf-8-sig',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
        write('cases.csv',rows);pairs=[]
        for r in rows:
            if not r['on']:continue
            off=next((x for x in rows if not x['on'] and x['layer']==r['layer'] and x['g']==r['g'] and x['de']==r['de']),None)
            if off:
                pairs.append(dict(layer=r['layer'],region=r['region'],split=r['split'],g=r['g'],De=r['de'],H_on=r['H'],S_on=r['S'],H_reduction_pct=100*(1-r['H']/off['H']),S_reduction_pct=100*(1-r['S']/off['S']),
                    needs_review=bool(max(r['mass_error'],off['mass_error'])>1e-7 or r['min_stretch']<=0 or off['min_stretch']<=0 or r['energy_balance_relative']>.005 or r['rest_energy_max_increase']>1e-5)))
        write('paired_effects.csv',pairs)
        qa=[]
        for r in pairs:
            if r['layer']!='refine':continue
            b=next((x for x in pairs if x['layer']=='base' and x['g']==r['g'] and x['De']==r['De']),None)
            if b is None:continue
            dh=abs(b['H_on']/r['H_on']-1);ds=abs(b['S_on']/r['S_on']-1)
            hp=abs(b['H_reduction_pct']-r['H_reduction_pct']);sp=abs(b['S_reduction_pct']-r['S_reduction_pct'])
            qa.append(dict(g=r['g'],De=r['De'],H_relative_difference=dh,S_relative_difference=ds,H_effect_difference_pp=hp,S_effect_difference_pp=sp,
                           needs_review=bool(dh>.01 or ds>.01 or hp>.02 or sp>.02)))
        write('refinement_review.csv',qa)
        atomic(batch/'batch_summary.json',dict(total=len(jobs),completed=len(rows),failed=failed,paired=len(pairs),elapsed_s=time.monotonic()-start,
            flagged_pairs=sum(x['needs_review'] for x in pairs),flagged_refinements=sum(x['needs_review'] for x in qa),status='EXPLORATORY_NOT_MATERIAL_VALIDATED'))
    finally:lock.unlink(missing_ok=True)
    if failed:raise SystemExit(f'{len(failed)} cases failed; rerun same command to retry')
if __name__=='__main__':main()

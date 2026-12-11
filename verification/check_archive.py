from pathlib import Path
import csv,json,hashlib,math
r=Path(__file__).resolve().parents[1]
def rows(p):return list(csv.DictReader((r/p).open(encoding='utf-8-sig')))
d=rows('data/combined_481_plot_data.csv');assert len(d)==481 and len({(a['g'],a['De']) for a in d})==481
p=rows('data/heldout_predictions.csv');assert len(p)==80
for key in ['H','S']:
    rmse=math.sqrt(sum((float(a[key+'_pred'])-float(a[key+'_true']))**2 for a in p)/len(p))
    assert rmse<0.00014
    print(key,'RMSE percentage points:',rmse)
m=rows('data/mechanism_refinement.csv');assert len(m)==6
assert max(abs(float(a['closure_Pa'])) for a in m)<1e-6
manifest=json.loads((r/'MANIFEST.json').read_text())
for path,digest in manifest.items():assert hashlib.sha256((r/path).read_bytes()).hexdigest()==digest,path
print('PASS: 481 pairs, 80 reserved responses, decomposition closure and',len(manifest),'file hashes')

"""V16 CPU-only retrospective audit of V13/V131/V14/V15 archives or directories.
No models, no original Valid/Test, no alternative checkpoint evaluation.
Requires numpy; run with --v13 --v131 --v14 --v15 --out.
"""
import argparse, csv, hashlib, io, json, tarfile
from pathlib import Path
from itertools import combinations
import numpy as np


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(b):
    return hashlib.sha256(b).hexdigest()


class Archive:
    def __init__(self, path):
        self.path = Path(path)
        self.tar = None if self.path.is_dir() else tarfile.open(self.path, 'r:*')
        if self.tar:
            names = [m.name for m in self.tar.getmembers() if m.isfile()]
            require(len(names) == len(set(names)), 'Duplicate archive members')
            roots = [n[:-len('locked_manifest.json')] for n in names if n.endswith('/locked_manifest.json')]
            require(len(roots) == 1, 'Expected exactly one manifest')
            self.root = roots[0]
        self.manifest = self.js('locked_manifest.json')
        self.report = self.js('report.json')
        self.lock = self.js('training_lock.json')
        self.release = self.js('release.json')
        require(self.report['status'] == 'complete', 'Incomplete report')
        self.check('locked_manifest.json', self.lock['manifest_sha256'])
        self.check('training_lock.json', self.release['training_lock_sha256'])

    def get(self, name):
        if self.tar:
            return self.tar.extractfile(self.root + name).read()
        return (self.path / name).read_bytes()

    def js(self, name):
        return json.loads(self.get(name))

    def check(self, name, sha):
        require(digest(self.get(name)) == sha, 'Hash mismatch: ' + name)

    def npz(self, name):
        with np.load(io.BytesIO(self.get(name)), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}


def mae(z):
    return float(np.abs(z['pred'].astype(float) - z['labels']).mean())


def error_parts(z):
    p, y = z['pred'].astype(float), z['labels'].astype(float)
    mag = np.abs(np.abs(p) - np.abs(y))
    pol = 2 * np.minimum(np.abs(p), np.abs(y)) * (p * y < 0)
    require(np.allclose(mag + pol, np.abs(p-y)), 'MAE decomposition mismatch')
    return mag, pol


def interval(d, g):
    names = np.unique(g)
    sums = np.array([d[g == k].sum() for k in names])
    counts = np.array([(g == k).sum() for k in names])
    ix = np.random.default_rng(720018).integers(0, len(names), (20000, len(names)))
    return np.quantile(sums[ix].sum(1)/counts[ix].sum(1), [.025,.975]).tolist()


def audit_job(a, j):
    root = 'jobs/' + j + '/'
    t = a.js(root+'training_report.json'); r = a.js(root+'outer_report.json')
    cfg = a.js(root+'config.json'); rp = a.js(root+'replay.json')
    require(t['status']=='complete' and cfg==t['config'] and cfg['job']==j, 'Config mismatch '+j)
    require(cfg['manifest_sha256']==a.lock['manifest_sha256'], 'Manifest mismatch '+j)
    a.check(root+'training_report.json', a.lock['training_report_hashes'][j])
    a.check(root+'replay.json', a.release['replay_hashes'][j])
    require(r['release_sha256']==digest(a.get('release.json')) and r['checkpoint_sha256']==t['checkpoint_sha256'] and r['epoch']==t['best']['epoch'], 'Outer binding '+j)
    require(rp['training_lock_sha256']==a.release['training_lock_sha256'] and rp['checkpoint_sha256']==t['checkpoint_sha256'], 'Replay binding '+j)
    require(0<=rp['replay']['max_abs']<=.002 and 0<=rp['replay']['mean_abs']<=.0002, 'Replay failed '+j)
    a.check(root+'history.csv', t['history_sha256'])
    h = list(csv.DictReader(io.StringIO(a.get(root+'history.csv').decode())))
    x = np.array([float(v['MAE_exact']) for v in h])
    require([int(v['epoch']) for v in h]==list(range(1,201)) and np.isfinite(x).all(), 'History mismatch '+j)
    e = int(np.argmin(x))
    require(e+1==t['best']['epoch'] and abs(x[e]-t['best']['MAE_exact'])<1e-10, 'Best epoch mismatch '+j)
    f = j.split('_')[0]; plan = a.manifest['folds'][f]
    arrays = {}
    for part,key,expected in [('selection',t['selection_sha256'],x[e]),('outer',r['predictions_sha256'],r['metrics']['MAE_exact'])]+([('fit',r['fit_predictions_sha256'],r['fit_metrics']['MAE_exact'])] if 'fit_predictions_sha256' in r else []):
        name=root+part+'_predictions.npz'; a.check(name,key); z=a.npz(name)
        require(z['ids'].tolist()==plan['ids'][part] and set(z['groups'])==set(plan['groups'][part]) and z['pred'].shape==z['labels'].shape==z['ids'].shape==z['groups'].shape and np.isfinite(z['pred']).all() and np.isfinite(z['labels']).all(), 'Sample mismatch '+j+part)
        require(abs(mae(z)-expected)<1e-8, 'MAE mismatch '+j+part); arrays[part]=z
    row=dict(job=j,epoch=e+1,selection_mae=x[e],outer_mae=mae(arrays['outer']),fit_mae=mae(arrays['fit']) if 'fit' in arrays else None,warmup_best=bool(e<20),median_mae=float(np.median(x)),top10_mean=float(np.sort(x)[:10].mean()),last20_mean=float(x[-20:].mean()))
    for k in (5,10):
        rolling=np.convolve(x,np.ones(k)/k,mode='valid'); i=int(np.argmin(rolling)); end=i+k
        row.update({f'roll{k}_start':i+1,f'roll{k}_end':end,f'roll{k}_mean':float(rolling[i]),f'roll{k}_end_mae':float(x[end-1]),f'roll{k}_gap':float(rolling[i]-x[e])})
    left=max(0,e-2); right=min(len(x),e+3)
    row['local5_gap']=float(x[left:right].mean()-x[e])
    z=arrays['selection']; err=np.abs(z['pred'].astype(float)-z['labels']); g=z['groups']; row['selection_ci']=interval(err,g)
    row['selection_video_macro']=float(np.mean([err[g==q].mean() for q in np.unique(g)]))
    row['selection_worst_video']=float(max(err[g==q].mean() for q in np.unique(g)))
    if 'weights_sha256' in cfg:
        a.check(root+'fit_weights.npz',cfg['weights_sha256']); a.check(root+'weight_stats.json',cfg['weight_stats_sha256']); w=a.npz(root+'fit_weights.npz'); z=arrays['fit']
        require(all(np.array_equal(w[k],z[k]) for k in ('ids','groups')), 'Weight IDs mismatch '+j)
        _,inv,n=np.unique(z['groups'],return_inverse=True,return_counts=True)
        expected=(len(inv)/(len(n)*n[inv])).astype(np.float32) if j.endswith('_v15') else np.ones(len(inv),np.float32)
        require(np.array_equal(w['weights'],expected), 'Weight formula mismatch '+j)
    return row, arrays


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def run(args):
    archives={k:Archive(getattr(args,k)) for k in ('v13','v131','v14','v15')}
    for child,parent in [('v131','v13'),('v15','v14')]:
        for name,sha in archives[child].manifest['prior_hashes'].items(): archives[parent].check(name,sha)
    archives['v13'].check('locked_manifest.json',archives['v14'].manifest['prior_manifest_sha256'])
    rows=[]; samples={}; plans={}; labels={}; group_rows=[]; contrasts=[]; weights=[]
    for tag,a in archives.items():
        for f,p in a.manifest['folds'].items():
            require(f not in plans or p==plans[f], 'Fold changed '+f); plans[f]=p
        for j in a.manifest['jobs']:
            require(j not in samples, 'Duplicate job '+j)
            row,z=audit_job(a,j); rows.append(row); samples[j]=z
            for part,arr in z.items():
                mag,pol=error_parts(arr); g=arr['groups']; y=arr['labels']; p=arr['pred']
                for i,v in zip(arr['ids'],y):
                    require(i not in labels or labels[i]==float(v),'Label mismatch '+str(i)); labels[i]=float(v)
                for q in np.unique(g):
                    mask=g==q; group_rows.append(dict(job=j,part=part,group=str(q),n=int(mask.sum()),mae=float((mag+pol)[mask].mean()),magnitude_mae=float(mag[mask].mean()),polarity_extra=float(pol[mask].mean()),bias=float((p[mask]-y[mask]).mean()),label_mean=float(y[mask].mean())))
    require(set(plans)==set('ABCDE') and len(rows)==16 and len(labels)==1284,'Unexpected scope')
    all_outer=[]
    for f,plan in sorted(plans.items()):
        all_outer+=plan['groups']['outer']; ids=plan['ids']['fit']; g=np.array([i.split('$_$')[0] for i in ids]); y=np.array([labels[i] for i in ids]); _,inv,n=np.unique(g,return_inverse=True,return_counts=True); w=len(y)/(len(n)*n[inv])
        weights.append(dict(fold=f,actual_v15=f in 'CDE',n=len(y),groups=len(n),mean_label=float(y.mean()),weighted_mean=float(np.average(y,weights=w)),mean_shift=float(np.average(y,weights=w)-y.mean()),positive=float((y>0).mean()),weighted_positive=float(np.average(y>0,weights=w)),negative=float((y<0).mean()),weighted_negative=float(np.average(y<0,weights=w)),abs_mean=float(np.abs(y).mean()),weighted_abs_mean=float(np.average(np.abs(y),weights=w)),ess=float(w.sum()**2/(w*w).sum())))
        b=samples[f+'_v34a']
        for j,z in samples.items():
            if not j.startswith(f+'_') or j==f+'_v34a': continue
            rec=dict(fold=f,job=j)
            for part in ('selection','outer'):
                a,c=b[part],z[part]; require(all(np.array_equal(a[k],c[k]) for k in ('ids','groups','labels')),'Pair mismatch '+j)
                am,ap=error_parts(a); cm,cp=error_parts(c); d=am+ap-cm-cp; gg=a['groups']; names=np.unique(gg); lo,hi=interval(d,gg)
                rec.update({part+'_gain':float(d.mean()),part+'_ci_low':lo,part+'_ci_high':hi,part+'_macro_gain':float(np.mean([d[gg==q].mean() for q in names])),part+'_positive_groups':int(sum(d[gg==q].mean()>0 for q in names)),part+'_groups':len(names),part+'_loo_min':float(min(d[gg!=q].mean() for q in names)),part+'_loo_max':float(max(d[gg!=q].mean() for q in names)),part+'_mag_gain':float((am-cm).mean()),part+'_pol_gain':float((ap-cp).mean()),part+'_bias_change':float((c['pred']-a['pred']).mean())})
            contrasts.append(rec)
    require(len(all_outer)==len(set(all_outer))==52,'Outer coverage mismatch')
    require(len(contrasts)==11,'Contrast count mismatch')
    sel=np.array([r['selection_gain'] for r in contrasts]); outer=np.array([r['outer_gain'] for r in contrasts])
    report=dict(status='complete',jobs=len(rows),epochs=200*len(rows),contrasts=len(contrasts),outer_groups=len(all_outer),label_count=len(labels),selection_outer_gain_pearson=float(np.corrcoef(sel,outer)[0,1]),sign_agreement=int(np.sum(np.sign(sel)==np.sign(outer))),selection_positive=int(sum(sel>0)),outer_positive=int(sum(outer>0)),both_positive=int(sum((sel>0)&(outer>0))),limitations=['Retrospective, same seed and overlapping training sets; contrasts are dependent.','Only selected checkpoints have predictions; rolling rules select hypothetical epochs, not evaluated models.','A/B video weights are counterfactual; C/D/E actual V15 rule.','Hashes bind available archives, not missing model tensors; no forward replay.','No original Valid/Test data used.'])
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    for name,table in [('epoch_diagnostics',rows),('video_diagnostics',group_rows),('paired_gains',contrasts),('fit_label_weights',weights)]: write_csv(out/(name+'.csv'),table)
    (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('V16_COMPLETE',json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('v13','v131','v14','v15','out'): p.add_argument('--'+k,required=True)
    run(p.parse_args())

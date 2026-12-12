"""V163: strict D baseline, 200 epochs, three seeds plus one repeat.
No original Valid/Test. Outer only after exact seed18 repeat and replay lock.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, csv
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import TEXT_train_v15 as v15
import TEXT_train_v161 as v161
import TEXT_determinism_audit_v162 as det
import TEXT_train_v3 as tr
from TEXT_valid_audit import seed_all, sha256, metric_dict
from core.metric import MetricsTop
from core.scheduler import get_scheduler

JOBS={'s18a':18,'s18b':18,'s1111':1111,'s1112':1112}
RULES=('single','smooth5')
EPOCHS=200
PROTOCOL='V163 strict D V34a baseline, three seeds and exact seed18 repeat'
PINS={'locked_manifest.json':'13f21badda700398bb730993db611cb6d8724b44b0b29b8e03bd4c206cec71b7',
      'report.json':'2e7e61404c380f06258ad762e6473bcac0a04f83ccfc7d172d0c0d00bd538794',
      'jobs/strict_a/report.json':'f4d5c613f6bc569ba6f128b74070133bedd2d61d81f94764d1a25e3f847cc459'}
require,read,atomic=v15.require,v15.read,v15.atomic
ENV_KEYS=('python','platform','torch','transformers','numpy','cuda','cudnn','gpu_name','capability','gpu_inventory','cuda_visible_devices','pythonhashseed','cublas_workspace','deterministic_algorithms','deterministic_warn_only','cudnn_deterministic','cudnn_benchmark','tf32_matmul','tf32_cudnn','float32_matmul_precision','strict')

def prior(root):
    root=Path(root)
    for name,h in PINS.items():require(sha256(root/name)==h,'V162 pin mismatch '+name)
    l=read(root/'locked_manifest.json'); r=read(root/'report.json'); a=read(root/'jobs/strict_a/report.json')
    require(l['protocol']==det.PROTOCOL and r['pairs']['strict']['trace_equal_complete'] and a['status']=='complete','V162 strict evidence missing')
    for name,h in a['files'].items():require(sha256(root/'jobs/strict_a'/name)==h,'V162 trace changed '+name)
    return l,read(root/'jobs/strict_a/environment.json'),det.lines(root/'jobs/strict_a/epoch_trace.jsonl'),v161.load_npz(root/'jobs/strict_a/selection_epochs.npz'),read(root/'jobs/strict_a/initial.json')

def get_lock(out):
    l=read(Path(out)/'locked_manifest.json'); old,*_=prior(l['prior'])
    require(l['protocol']==PROTOCOL and l['git_commit']==v15.head() and l['jobs']==JOBS and tuple(l['rules'])==RULES and l['epochs']==EPOCHS and l['prior_pins']==PINS and l['fold']==old['fold'] and l['bert_hashes']==old['bert_hashes'],'Manifest mismatch')
    require(sha256(l['data'])==v15.DATA_SHA==l['data_sha256'],'Data changed')
    return l

def prepare(a):
    old,*_=prior(a.prior)
    require(sha256(a.data)==v15.DATA_SHA and det.fingerprint_bert(a.bert_path)==old['bert_hashes'],'Data/BERT mismatch')
    ma=v15.args_for(a.data,a.bert_path,-1); _,_,ids,g=v15.dataset(ma)
    fold=v161.plan_for(ids,g); require(fold==old['fold'] and fold['counts']==dict(fit=850,selection=173,outer=261),'D split mismatch')
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False); (out/'jobs').mkdir()
    atomic(out/'locked_manifest.json',dict(protocol=PROTOCOL,git_commit=v15.head(),jobs=JOBS,rules=RULES,epochs=EPOCHS,prior_pins=PINS,prior=str(Path(a.prior).resolve()),data=str(Path(a.data).resolve()),data_sha256=v15.DATA_SHA,bert_path=str(Path(a.bert_path).resolve()),bert_hashes=old['bert_hashes'],fold=fold))
    get_lock(out); print('V163_PREPARE_COMPLETE',flush=True)

def setup(l,j,device):
    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8' and os.environ.get('PYTHONHASHSEED')=='18','Launch environment mismatch')
    require(det.fingerprint_bert(l['bert_path'])==l['bert_hashes'],'BERT files changed')
    torch.use_deterministic_algorithms(True,warn_only=False)
    seed_all(JOBS[j]); ma,full,ix=v161.data_plan(l,device); ma.seed=JOBS[j]
    torch.cuda.set_device(ma.device_obj)
    env=det.environment(ma.device_obj,True); _,ref,*_=prior(l['prior'])
    require(all(env[k]==ref[k] for k in ENV_KEYS),'Environment differs from V162: '+str([k for k in ENV_KEYS if env[k]!=ref[k]]))
    return ma,full,ix,env

def train(a):
    out=Path(a.out); l=get_lock(out); j=a.job; s=JOBS[j]; d=out/'jobs'/j
    ma,full,ix,env=setup(l,j,a.device); d.mkdir(exist_ok=False); atomic(d/'environment.json',env)
    fit,fy,_,_=v15.subset(*full,ix['fit']); sel,sy,si,sg=v15.subset(*full,ix['selection']); del full
    seed_all(s); model=v15.model_for(ma,'v34a'); initial=det.full_state(model); model=model.to(ma.device_obj); seed_all(s+300000)
    opt,gp=v15.make_optimizer(model,'v34a'); sch=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS))
    require(sum(gp.values())==v15.PARAMS,'Parameter count mismatch')
    init=dict(full_state=initial,rng=det.rng_state(ma.device_obj),group_params=gp,torch_version=str(torch.__version__),first_lr=list(v15.check_lr(opt,'v34a')))
    atomic(d/'initial.json',init)
    cfg=dict(protocol=PROTOCOL,job=j,seed=s,manifest_sha256=sha256(out/'locked_manifest.json'),epochs=EPOCHS,batch_size=v15.BATCH,variant='v34a',loss='mse',alignment='reverse',depth=3,num_experts=5,top_k=3,capacity_factor=1.,bert_lr=1e-4,other_lr=1e-4,weight_decay=v15.WD,group_params=gp,strict=True)
    atomic(d/'config.json',cfg); metric=MetricsTop().getMetics('mosi'); curve=[]; preds=[]; best={}
    for e in range(1,EPOCHS+1):
        bl,ol=v15.check_lr(opt,'v34a'); loss=tr.train_epoch(model,opt,fit,fy,ma,'mse',0.,e,None)
        m,p,_=tr.evaluate(model,sel,sy,ma,metric); curve.append(m['MAE_exact']); preds.append(p.copy())
        vals={'single':curve[-1]}
        if e>=5:vals['smooth5']=float(v161.rolling(curve)[-1])
        det.append(d/'epoch_trace.jsonl',dict(epoch=e,bert_lr=bl,other_lr=ol,train_loss=loss,metrics=m,selection_sha256=det.array_hash(p),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
        for rule,value in vals.items():
            if rule not in best or value<best[rule]['criterion']:
                best[rule]=dict(epoch=e,criterion=value,metrics=m)
                tr.atomic_checkpoint(d/(rule+'.pth'),model,e,m,cfg)
        sch.step(); atomic(d/'progress.json',dict(completed_epochs=e,best=best))
        print('V163_EPOCH',j,e,m['MAE_exact'],{k:b['epoch'] for k,b in best.items()},flush=True)
    np.savez_compressed(d/'selection_epochs.npz',pred=np.stack(preds),labels=sy.numpy(),ids=si,groups=sg)
    for rule,b in best.items():b['checkpoint_sha256']=sha256(d/(rule+'.pth'))
    files={n:sha256(d/n) for n in ('config.json','initial.json','environment.json','epoch_trace.jsonl','selection_epochs.npz','progress.json')}
    atomic(d/'training_report.json',dict(status='complete',config=cfg,best=best,files=files)); print('V163_TRAIN_COMPLETE',j,flush=True)

def verify(out,l,j,weights=True):
    d=out/'jobs'/j; r=read(d/'training_report.json'); cfg=read(d/'config.json')
    require(r['status']=='complete' and cfg==r['config'] and cfg['job']==j and cfg['seed']==JOBS[j] and cfg['protocol']==PROTOCOL and cfg['manifest_sha256']==sha256(out/'locked_manifest.json'),'Training binding mismatch')
    for n,h in r['files'].items():require(sha256(d/n)==h,'Artifact changed '+j+'/'+n)
    h=det.lines(d/'epoch_trace.jsonl'); z=v161.load_npz(d/'selection_epochs.npz')
    require([x['epoch'] for x in h]==list(range(1,EPOCHS+1)) and z['pred'].shape==(EPOCHS,173),'Incomplete history')
    for x,p in zip(h,z['pred']):
        a=dict(z,pred=p); v161.check_array(a,l,'selection'); require(det.array_hash(p)==x['selection_sha256'],'Prediction hash mismatch')
        v161.audit.metric_match(metric_dict(MetricsTop().getMetics('mosi'),p,z['labels']),x['metrics'],1e-8)
    ch=v161.choices([x['metrics']['MAE_exact'] for x in h]); pr=read(d/'progress.json')
    require(pr['completed_epochs']==EPOCHS and set(r['best'])==set(RULES),'Incomplete choices')
    for rule,b in r['best'].items():
        require({k:b[k] for k in ('epoch','criterion')}==ch[rule] and b['metrics']==h[b['epoch']-1]['metrics'] and pr['best'][rule]=={k:b[k] for k in ('epoch','criterion','metrics')},'Selection mismatch')
        if weights:require(sha256(d/(rule+'.pth'))==b['checkpoint_sha256'],'Checkpoint changed')
    return r,h,z,read(d/'initial.json')

def equality(a,b):
    _,ha,za,ia=a; _,hb,zb,ib=b
    return dict(initial_equal=ia==ib,history_equal=ha==hb,predictions_equal=all(np.array_equal(za[k],zb[k]) for k in ('pred','labels','ids','groups')),first_epoch_difference=next((x['epoch'] for x,y in zip(ha,hb) if x!=y),None),max_prediction_difference=float(np.max(np.abs(za['pred'].astype(float)-zb['pred']))))

def lock_training(a):
    out=Path(a.out); l=get_lock(out); require(not (out/'training_lock.json').exists(),'Already locked'); runs={j:verify(out,l,j) for j in JOBS}
    pair=equality(runs['s18a'],runs['s18b']); ok=all(pair[k] for k in ('initial_equal','history_equal','predictions_equal'))
    _,_,h,z,i=prior(l['prior']); prefix={j:equality((None,runs[j][1][:10],dict(runs[j][2],pred=runs[j][2]['pred'][:10]),runs[j][3]),(None,h,z,i)) for j in ('s18a','s18b')}
    atomic(out/'training_lock.json',dict(protocol=PROTOCOL,manifest_sha256=sha256(out/'locked_manifest.json'),reports={j:sha256(out/'jobs'/j/'training_report.json') for j in JOBS},repeat=pair,strict_pass=ok,v162_prefix=prefix))
    print('V163_STRICT_PASS',ok,pair,'V162_PREFIX',prefix,flush=True)
    require(ok,'Seed18 repeat failed: stop before Outer; package diagnostic results')

def locked(out,l):
    t=read(out/'training_lock.json'); require(t['protocol']==PROTOCOL and t['strict_pass'] is True and t['manifest_sha256']==sha256(out/'locked_manifest.json') and set(t['reports'])==set(JOBS),'Training gate failed')
    for j,h in t['reports'].items():require(sha256(out/'jobs'/j/'training_report.json')==h,'Training report changed')
    return t

def replay_hashes(out,l):
    result={}
    for j in JOBS:
        d=out/'jobs'/j; r=read(d/'replay.json'); b=read(d/'training_report.json')['best']
        require(r['job']==j and r['lock_sha256']==sha256(out/'training_lock.json') and set(r['rules'])==set(RULES),'Replay binding')
        for k,q in r['rules'].items():require(q['checkpoint_sha256']==b[k]['checkpoint_sha256'] and q['max_abs']<=.002 and q['mean_abs']<=.0002,'Replay failed')
        result[j]=sha256(d/'replay.json')
    return result

def evaluate(a,score=False):
    out=Path(a.out); l=get_lock(out); locked(out,l); j=a.job; d=out/'jobs'/j
    if score:
        rel=read(out/'release.json'); require(rel['lock_sha256']==sha256(out/'training_lock.json') and rel['replays']==replay_hashes(out,l),'Release mismatch')
    r,h,z,_=verify(out,l,j); ma,full,ix,env=setup(l,j,a.device); result={}
    sel,sy,si,sg=v15.subset(*full,ix['selection']); v161.paired(dict(ids=si,groups=sg,labels=sy.numpy()),z)
    for rule,b in r['best'].items():
        seed_all(JOBS[j]); model=v15.model_for(ma,'v34a'); ck=torch.load(d/(rule+'.pth'),map_location='cpu')
        require(ck['config']==r['config'] and ck['epoch']==b['epoch'],'Checkpoint metadata mismatch'); v161.audit.metric_match(ck['metrics'],b['metrics'],1e-8)
        model.load_state_dict(ck['state_dict'],strict=True); del ck
        require(det.full_state(model)==h[b['epoch']-1]['full_state'],'Checkpoint tensor mismatch')
        model=model.to(ma.device_obj).eval().requires_grad_(False); metric=MetricsTop().getMetics('mosi')
        _,p,_=tr.evaluate(model,sel,sy,ma,metric); diff=np.abs(p-z['pred'][b['epoch']-1]); require(diff.max()<=.002 and diff.mean()<=.0002,'Selection replay failed')
        q=dict(checkpoint_sha256=b['checkpoint_sha256'],epoch=b['epoch'],max_abs=float(diff.max()),mean_abs=float(diff.mean()))
        if score:
            x,y,i,g=v15.subset(*full,ix['outer']); _,p,_=tr.evaluate(model,x,y,ma,metric); ar=dict(pred=p,labels=y.numpy(),ids=i,groups=g); v161.check_array(ar,l,'outer')
            path=d/(rule+'_outer.npz'); np.savez_compressed(path,**ar); q.update(metrics=v15.both_metrics(p,y.numpy()),predictions_sha256=sha256(path))
        result[rule]=q; del model
    atomic(d/('outer_report.json' if score else 'replay.json'),dict(job=j,lock_sha256=sha256(out/'training_lock.json'),release_sha256=sha256(out/'release.json') if score else None,rules=result)); print('V163_SCORE' if score else 'V163_REPLAY_PASS',j,flush=True)

def release(a):
    out=Path(a.out); l=get_lock(out); locked(out,l); require(not (out/'release.json').exists(),'Already released'); atomic(out/'release.json',dict(lock_sha256=sha256(out/'training_lock.json'),replays=replay_hashes(out,l))); print('V163_RELEASE_COMPLETE',flush=True)

def merge(a):
    out=Path(a.out); l=get_lock(out); t=locked(out,l); rel=read(out/'release.json'); require(rel['lock_sha256']==sha256(out/'training_lock.json') and rel['replays']==replay_hashes(out,l),'Release mismatch'); rows=[]; arrays={}
    for j in JOBS:
        d=out/'jobs'/j; r=read(d/'outer_report.json'); b=read(d/'training_report.json')['best']; require(r['job']==j and r['release_sha256']==sha256(out/'release.json') and set(r['rules'])==set(RULES),'Outer binding')
        for k,q in r['rules'].items():
            path=d/(k+'_outer.npz'); require(q['predictions_sha256']==sha256(path) and q['checkpoint_sha256']==b[k]['checkpoint_sha256'] and q['epoch']==b[k]['epoch'],'Outer artifact mismatch')
            z=v161.load_npz(path); v161.check_array(z,l,'outer'); m=v15.both_metrics(z['pred'],z['labels']); require(m==q['metrics'],'Metric mismatch'); arrays[j,k]=z
            rows.append(dict(job=j,seed=JOBS[j],rule=k,epoch=q['epoch'],selection_mae=b[k]['metrics']['MAE_exact'],**m))
    for k in RULES:
        v161.paired(arrays['s18a',k],arrays['s18b',k]); require(np.array_equal(arrays['s18a',k]['pred'],arrays['s18b',k]['pred']),'Seed18 Outer repeat failed')
    stats={}; gains={}
    for k in RULES:
        chosen=[r for r in rows if r['job']!='s18b' and r['rule']==k]; stats[k]={m:dict(mean=float(np.mean([r[m] for r in chosen])),sd=float(np.std([r[m] for r in chosen],ddof=1))) for m in v15.both_metrics(arrays['s18a',k]['pred'],arrays['s18a',k]['labels'])}
    for j in ('s18a','s1111','s1112'):gains[j]=v161.contrast(arrays[j,'single'],arrays[j,'smooth5'])
    with (out/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    atomic(out/'report.json',dict(status='complete',protocol=PROTOCOL,strict_pass=True,repeat=t['repeat'],v162_prefix=t['v162_prefix'],rows=rows,three_seed_stats=stats,smooth5_contrasts=gains,limitations=['One previously inspected D fold; not independent confirmation.','Three unique seeds; s18b excluded from statistics.','No original Valid/Test evaluation; Smooth5 is diagnostic, not automatically selected.']))
    print('V163_COMPLETE',flush=True)

def self_test():
    x=np.array([.9,.8,.2,.8,.8,.5,.5,.5,.5,.5]); require(v161.choices(x)['smooth5']['epoch']==10,'Rolling rule failed')
    a=(None,[dict(epoch=1)],dict(pred=np.ones((1,2)),labels=np.ones(2),ids=np.array(['a','b']),groups=np.array(['a','b'])),{'x':1}); require(equality(a,a)['history_equal'] and equality(a,a)['predictions_equal'],'Repeat check failed'); print('V163_SELF_TEST_PASS',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='mode',required=True); sub.add_parser('self-test')
    q=sub.add_parser('prepare')
    for k in ('data','bert-path','prior','out'):q.add_argument('--'+k,required=True)
    for mode in ('train','replay','score'):
        q=sub.add_parser(mode);q.add_argument('--out',required=True);q.add_argument('--job',choices=JOBS,required=True);q.add_argument('--device',type=int,required=True)
    for mode in ('lock-training','release','merge'):
        q=sub.add_parser(mode);q.add_argument('--out',required=True)
    a=p.parse_args()
    if a.mode=='self-test':self_test()
    else:{'prepare':prepare,'train':train,'lock-training':lock_training,'replay':lambda a:evaluate(a),'release':release,'score':lambda a:evaluate(a,True),'merge':merge}[a.mode](a)

if __name__=='__main__':main()

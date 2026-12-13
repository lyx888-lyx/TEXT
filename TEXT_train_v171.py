"""V17.1: expectation-only MSE, fixed D, three seeds; no original Valid/Test.
Reuse V17 head/initialization and strict environment. CDF is diagnostic only.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, csv
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import TEXT_train_v17 as ord17
import TEXT_train_v163 as base
import TEXT_train_v161 as dual
import TEXT_train_v15 as v15
import TEXT_determinism_audit_v162 as det
import TEXT_train_v3 as tr
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import sha256
from core.scheduler import get_scheduler

JOBS, RULES, EPOCHS = ord17.JOBS, ord17.RULES, ord17.EPOCHS
require, read, atomic = v15.require, v15.read, v15.atomic
PROTOCOL = 'V171 expectation MSE only; identical V17 head/init; strict D three seeds'
PINS = {
    'locked_manifest.json':'9dce3700218edb9b00c6244ebb7a5dc726b710a185ede020f470cd3c0093cda4',
    'training_lock.json':'911ffb68b63abb0a0e433d1cc74dc437e97b7b3e75dc869761f21d209b071afa',
    'release.json':'4d859b271098465343763badc869ff6aaa41a7cdbc5291df52b927d85cf54c90',
    'smoke.json':'8969e7c57df0fc0acaa65d23723b2d57575de03a96039317b5f066c7851ab893',
    'jobs/s18a/outer_report.json':'627225f3447e30a8fae8df43fccfe061a14f0236d9003e63452bea5aa6502a8f',
    'jobs/s1111/outer_report.json':'ee688b6f6888827bd339b04fe475bfeb833ea07e36cfdda1d14f374f632d5488',
    'jobs/s1112/outer_report.json':'98c269b20ceb93da2d3c1e9643b1bc8bf7b5b19f97b71e20aa76c2b1ad94deae',
}
SCREEN = 'EM vs scalar Single: mean gain >= .01, 3/3 positive, mean Non0 Acc2 and Corr drops <= .01'


def objective(p, prob, y, centers):
    loss = torch.nn.functional.mse_loss(p.reshape(-1), y.reshape(-1))
    with torch.no_grad():
        rps = (ord17.cdf(prob.detach())-ord17.cdf(ord17.soft_targets(y, centers))).square().sum(1).mean()
    return loss, rps


def historical(l):
    old = ord17.history_root(l['prior']); root = Path(l['ordinal_prior'])
    for name,h in PINS.items(): require(sha256(root/name)==h, 'V17 pin mismatch '+name)
    m=read(root/'locked_manifest.json'); t=read(root/'training_lock.json'); r=read(root/'release.json')
    require(m['protocol']==ord17.PROTOCOL and m['jobs']==JOBS and m['epochs']==EPOCHS and tuple(m['rules'])==RULES and m['prior_pins']==ord17.PINS and m['fold']==old['fold']==l['fold'] and m['bert_hashes']==old['bert_hashes']==l['bert_hashes'], 'Historical manifest mismatch')
    require(t['manifest_sha256']==PINS['locked_manifest.json'] and r['lock_sha256']==PINS['training_lock.json'], 'V17 lock mismatch')
    for j in JOBS:
        d=root/'jobs'/j
        require(sha256(d/'training_report.json')==t['reports'][j] and sha256(d/'replay.json')==r['replays'][j], 'V17 report binding mismatch')
    return old,m


def get_lock(out):
    l=read(Path(out)/'locked_manifest.json')
    require(l['protocol']==PROTOCOL and l['git_commit']==v15.head() and l['jobs']==JOBS and tuple(l['rules'])==RULES and l['epochs']==EPOCHS and l['ordinal_pins']==PINS and l['screen']==SCREEN, 'Manifest mismatch')
    historical(l); require(sha256(l['data'])==l['data_sha256']==v15.DATA_SHA, 'Data changed'); return l


def verify_ordinal(root,l,j,archived=False):
    root=Path(root); d=root/'jobs'/j; r=read(d/'training_report.json'); cfg=read(d/'config.json')
    require(r['status']=='complete' and cfg==r['config'] and cfg['job']==j and cfg['seed']==JOBS[j] and cfg['epochs']==EPOCHS and cfg['batch_size']==v15.BATCH and cfg['strict'] is True and cfg['parameters']==ord17.PARAMS and cfg['manifest_sha256']==sha256(root/'locked_manifest.json'), 'Training configuration mismatch')
    require(cfg['protocol']==(ord17.PROTOCOL if archived else PROTOCOL) and cfg['loss']==('expectation_mse_plus_sum_squared_cdf' if archived else 'expectation_mse_only'), 'Loss configuration mismatch')
    for n,h in r['files'].items(): require(sha256(d/n)==h,'Training artifact changed '+n)
    h=det.lines(d/'epoch_trace.jsonl'); z=dual.load_npz(d/'selection_epochs.npz'); init=read(d/'initial.json')
    refdir=Path(l['prior'])/'jobs'/j; ref=read(refdir/'initial.json'); oldh=det.lines(refdir/'epoch_trace.jsonl')
    br=read(refdir/'training_report.json'); require(sha256(refdir/'epoch_trace.jsonl')==br['files']['epoch_trace.jsonl'],'Baseline history changed')
    require(init['baseline_full_state']==ref['full_state'] and init['rng']==ref['rng'] and init['group_params']==cfg['group_params'] and init['group_params']['bert']==ref['group_params']['bert'] and init['group_params']['other']==ref['group_params']['other']+390, 'Initialization/group mismatch')
    if not archived: require(init==read(Path(l['ordinal_prior'])/'jobs'/j/'initial.json'), 'V17 exact initialization mismatch')
    env,oldenv=read(d/'environment.json'),read(refdir/'environment.json'); require(all(env[k]==oldenv[k] for k in base.ENV_KEYS),'Environment mismatch')
    require([x['epoch'] for x in h]==list(range(1,EPOCHS+1)) and len(oldh)==EPOCHS and z['pred'].shape==(EPOCHS,173),'Incomplete history')
    ord17.check_prob(z['pred'],z['prob'])
    for x,b,p,q in zip(h,oldh,z['pred'],z['prob']):
        require(all(x[k]==b[k] for k in ('epoch','bert_lr','other_lr')),'LR mismatch')
        require(abs(x['train_loss']-x['train_mse']-(x['train_rps'] if archived else 0.))<1e-5 and min(x['train_mse'],x['train_rps'])>=0,'Loss mismatch')
        dual.check_array(dict(z,pred=p),l,'selection'); require(det.array_hash(p)==x['selection_sha256'] and det.array_hash(q)==x['prob_sha256'],'Prediction hash mismatch')
        require(v15.both_metrics(p,z['labels'])==x['metrics'],'Selection metric mismatch')
    ch=dual.choices([x['metrics']['MAE_exact'] for x in h]); pr=read(d/'progress.json')
    require(pr['completed_epochs']==EPOCHS and set(r['best'])==set(RULES),'Incomplete choices')
    for k,b in r['best'].items():
        require({n:b[n] for n in ('epoch','criterion')}==ch[k] and b['metrics']==h[b['epoch']-1]['metrics'] and pr['best'][k]=={n:b[n] for n in ('epoch','criterion','metrics')},'Selection mismatch')
        if not archived: require(sha256(d/(k+'.pth'))==b['checkpoint_sha256'],'Checkpoint changed')
    return r,h,z


def prepare(a):
    old=ord17.history_root(a.prior)
    require(sha256(a.data)==v15.DATA_SHA and det.fingerprint_bert(a.bert_path)==old['bert_hashes'],'Data/BERT changed')
    ma=v15.args_for(a.data,a.bert_path,-1); _,_,ids,g=v15.dataset(ma); fold=dual.plan_for(ids,g)
    require(fold==old['fold'] and fold['counts']==dict(fit=850,selection=173,outer=261),'D split mismatch')
    l=dict(protocol=PROTOCOL,git_commit=v15.head(),jobs=JOBS,rules=RULES,epochs=EPOCHS,screen=SCREEN,ordinal_pins=PINS,prior=str(Path(a.prior).resolve()),ordinal_prior=str(Path(a.ordinal_prior).resolve()),data=str(Path(a.data).resolve()),data_sha256=v15.DATA_SHA,bert_path=str(Path(a.bert_path).resolve()),bert_hashes=old['bert_hashes'],fold=fold)
    old,_=historical(l)
    for j in JOBS:
        br,bh,bz,bi=base.verify(Path(l['prior']),old,j,weights=False)
        ar,ah,az=verify_ordinal(l['ordinal_prior'],l,j,True)
        dual.paired(bz,az)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False); (out/'jobs').mkdir(); atomic(out/'locked_manifest.json',l); get_lock(out)
    print('V171_PREPARE_COMPLETE',flush=True)


def build(l,j,ma):
    model,opt,init=ord17.build(l,j,ma)
    require(init==read(Path(l['ordinal_prior'])/'jobs'/j/'initial.json'),'V17 exact initialization mismatch')
    return model,opt,init


def train_epoch(model,opt,data,y,ma,e,smoke=False):
    model.train(); order=np.random.default_rng(ma.seed+100000+e).permutation(len(y)); starts=list(range(0,len(order),ma.batch_size))
    if smoke: starts=[starts[0],starts[-1]]
    total=np.zeros(2,dtype=np.float64); n=0
    for start in starts:
        ix=order[start:start+ma.batch_size]; b,target=tr.make_batch(data,y,ix,ma.device_obj); opt.zero_grad(set_to_none=True)
        p=model(**b).reshape(-1); loss,rps=objective(p,model.cls_head.last_prob,target,model.cls_head.centers)
        require(torch.isfinite(loss) and torch.isfinite(rps) and not rps.requires_grad,'Nonfinite loss or attached diagnostic'); loss.backward()
        if smoke:
            grad=model.cls_head.cls_head[-1].weight.grad; require(grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0,'Gradient failed')
        opt.step(); model.cls_head.last_prob=None; total+=np.array([float(loss.detach()),float(rps)])*len(ix); n+=len(ix)
    return (total/n).tolist()


def smoke(a):
    out=Path(a.out); l=get_lock(out); j='s18a'; ma,full,ix,env=ord17.setup(l,j,a.device)
    fit,fy,_,_=v15.subset(*full,ix['fit']); sel,sy,_,_=v15.subset(*full,ix['selection']); model,opt,init=build(l,j,ma)
    sch=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS)); losses=train_epoch(model,opt,fit,fy,ma,1,True); m,_,_=ord17.evaluate(model,sel,sy,ma)
    atomic(out/'smoke.json',dict(status='pass',manifest_sha256=sha256(out/'locked_manifest.json'),initial=init,losses=losses,metrics=m)); print('V171_GPU_SMOKE_PASS',flush=True)


def train(a):
    out=Path(a.out); l=get_lock(out); j=a.job; d=out/'jobs'/j; s=read(out/'smoke.json')
    require(s['status']=='pass' and s['manifest_sha256']==sha256(out/'locked_manifest.json'),'Smoke missing')
    ma,full,ix,env=ord17.setup(l,j,a.device); fit,fy,_,_=v15.subset(*full,ix['fit']); sel,sy,si,sg=v15.subset(*full,ix['selection']); del full
    model,opt,init=build(l,j,ma); sch=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS)); d.mkdir(exist_ok=False); atomic(d/'initial.json',init); atomic(d/'environment.json',env)
    cfg=dict(protocol=PROTOCOL,job=j,seed=JOBS[j],manifest_sha256=sha256(out/'locked_manifest.json'),epochs=EPOCHS,batch_size=v15.BATCH,variant='v171em',loss='expectation_mse_only',strict=True,group_params=init['group_params'],parameters=ord17.PARAMS)
    atomic(d/'config.json',cfg); curve=[]; preds=[]; probs=[]; best={}
    for e in range(1,EPOCHS+1):
        bl,ol=v15.check_lr(opt,'v34a'); mse,rps=train_epoch(model,opt,fit,fy,ma,e); m,p,q=ord17.evaluate(model,sel,sy,ma); curve.append(m['MAE_exact']); preds.append(p.copy()); probs.append(q.copy())
        vals={'single':curve[-1]}
        if e>=5: vals['smooth5']=float(dual.rolling(curve)[-1])
        det.append(d/'epoch_trace.jsonl',dict(epoch=e,bert_lr=bl,other_lr=ol,train_loss=mse,train_mse=mse,train_rps=rps,metrics=m,selection_sha256=det.array_hash(p),prob_sha256=det.array_hash(q),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
        for k,value in vals.items():
            if k not in best or value<best[k]['criterion']:
                best[k]=dict(epoch=e,criterion=value,metrics=m); tr.atomic_checkpoint(d/(k+'.pth'),model,e,m,cfg)
        sch.step(); atomic(d/'progress.json',dict(completed_epochs=e,best=best)); print('V171_EPOCH',j,e,m['MAE_exact'],mse,rps,{k:b['epoch'] for k,b in best.items()},flush=True)
    np.savez_compressed(d/'selection_epochs.npz',pred=np.stack(preds),prob=np.stack(probs),labels=sy.numpy(),ids=si,groups=sg)
    for k,b in best.items(): b['checkpoint_sha256']=sha256(d/(k+'.pth'))
    files={n:sha256(d/n) for n in ('config.json','initial.json','environment.json','epoch_trace.jsonl','selection_epochs.npz','progress.json')}
    atomic(d/'training_report.json',dict(status='complete',config=cfg,best=best,files=files)); print('V171_TRAIN_COMPLETE',j,flush=True)


def lock_training(a):
    out=Path(a.out); l=get_lock(out); require(not (out/'training_lock.json').exists(),'Already locked')
    for j in JOBS: verify_ordinal(out,l,j)
    atomic(out/'training_lock.json',dict(protocol=PROTOCOL,manifest_sha256=sha256(out/'locked_manifest.json'),reports={j:sha256(out/'jobs'/j/'training_report.json') for j in JOBS})); print('V171_TRAINING_LOCK_COMPLETE',flush=True)


def locked(out):
    t=read(out/'training_lock.json'); require(t['protocol']==PROTOCOL and t['manifest_sha256']==sha256(out/'locked_manifest.json') and set(t['reports'])==set(JOBS),'Lock mismatch')
    for j,h in t['reports'].items(): require(sha256(out/'jobs'/j/'training_report.json')==h,'Training report changed')


def score(a,outer=False):
    out=Path(a.out); l=get_lock(out); locked(out); j=a.job; d=out/'jobs'/j
    if outer: ord17.check_release(out)
    filename='outer_report.json' if outer else 'replay.json'; require(not (d/filename).exists(),'Already evaluated')
    r,h,z=verify_ordinal(out,l,j); ma,full,ix,_=ord17.setup(l,j,a.device); result={}
    sel,sy,si,sg=v15.subset(*full,ix['selection']); dual.paired(dict(ids=si,groups=sg,labels=sy.numpy()),z)
    for k,b in r['best'].items():
        model,opt,_=build(l,j,ma); del opt; ck=torch.load(d/(k+'.pth'),map_location='cpu')
        require(ck['config']==r['config'] and ck['epoch']==b['epoch'] and ck['metrics']==b['metrics'] and ck['epoch_semantics']=='actual completed epoch','Checkpoint metadata mismatch')
        model.load_state_dict(ck['state_dict'],strict=True); del ck; require(det.full_state(model)==h[b['epoch']-1]['full_state'],'Checkpoint tensor mismatch')
        model.eval().requires_grad_(False); _,p,prob=ord17.evaluate(model,sel,sy,ma); e=b['epoch']-1; diff=float(np.abs(p-z['pred'][e]).max()); pdiff=float(np.abs(prob-z['prob'][e]).max()); require(diff==pdiff==0.,'Strict replay failed')
        q=dict(epoch=b['epoch'],checkpoint_sha256=b['checkpoint_sha256'],max_abs=diff,prob_max_abs=pdiff)
        if outer:
            x,y,i,g=v15.subset(*full,ix['outer']); m,p,prob=ord17.evaluate(model,x,y,ma); ar=dict(pred=p,prob=prob,labels=y.numpy(),ids=i,groups=g); dual.check_array(ar,l,'outer'); path=d/(k+'_outer.npz'); np.savez_compressed(path,**ar); q.update(metrics=m,predictions_sha256=sha256(path))
        result[k]=q; del model
    atomic(d/filename,dict(job=j,lock_sha256=sha256(out/'training_lock.json'),release_sha256=sha256(out/'release.json') if outer else None,rules=result)); print('V171_OUTER_SCORE_COMPLETE' if outer else 'V171_REPLAY_PASS',j,flush=True)


def release(a):
    out=Path(a.out); get_lock(out); locked(out); require(not (out/'release.json').exists(),'Already released'); atomic(out/'release.json',dict(lock_sha256=sha256(out/'training_lock.json'),replays=ord17.replays(out))); print('V171_RELEASE_COMPLETE',flush=True)


def outer_arrays(root,l,j,r,ordinal):
    d=Path(root)/'jobs'/j; o=read(d/'outer_report.json'); require(o['job']==j and o['lock_sha256']==sha256(Path(root)/'training_lock.json') and o['release_sha256']==sha256(Path(root)/'release.json') and set(o['rules'])==set(RULES),'Outer binding mismatch'); result={}
    for k,q in o['rules'].items():
        b=r['best'][k]; p=d/(k+'_outer.npz'); require(q['epoch']==b['epoch'] and q['checkpoint_sha256']==b['checkpoint_sha256'] and q['predictions_sha256']==sha256(p) and q['max_abs']==0.,'Outer artifact mismatch')
        z=dual.load_npz(p); dual.check_array(z,l,'outer'); require(v15.both_metrics(z['pred'],z['labels'])==q['metrics'],'Outer metrics mismatch')
        if ordinal: ord17.check_prob(z['pred'],z['prob']); require(q['prob_max_abs']==0.,'Probability replay mismatch')
        result[k]=(z,q['metrics'],q['epoch'])
    return result


def aggregate(delta,contrasts,g):
    d=np.stack(delta).mean(0); gains={k:float(np.mean([x['metric_gains'][k] for x in contrasts])) for k in contrasts[0]['metric_gains']}
    return dict(mae_gain=float(d.mean()),conditional_video_ci=v7.interval(d,g),positive_seeds=int(sum(x['mae_gain']>0 for x in contrasts)),metric_gains=gains,per_seed_gains=[x['mae_gain'] for x in contrasts])


def merge(a):
    out=Path(a.out); l=get_lock(out); locked(out); ord17.check_release(out); old,_=historical(l); require(not (out/'report.json').exists(),'Already merged')
    rows=[]; regions=[]; videos=[]; contrasts={}; deltas={}; ref=None
    pairs={'em_vs_scalar':('v34a','v171em'),'cdf_increment':('v171em','v17'),'full_vs_scalar':('v34a','v17')}
    for j in JOBS:
        br,_,bz,_=base.verify(Path(l['prior']),old,j,weights=False); ar,_,az=verify_ordinal(l['ordinal_prior'],l,j,True); er,_,ez=verify_ordinal(out,l,j)
        zall={'v34a':outer_arrays(l['prior'],l,j,br,False),'v17':outer_arrays(l['ordinal_prior'],l,j,ar,True),'v171em':outer_arrays(out,l,j,er,True)}
        dual.paired(bz,az); dual.paired(bz,ez)
        for k in RULES:
            for name,v in zall.items():
                z,m,e=v[k]; rows.append(dict(job=j,seed=JOBS[j],rule=k,model=name,epoch=e,**m))
                if ref is None: ref=z
                else: dual.paired(ref,z)
            for name,(a0,b0) in pairs.items():
                a1,b1=zall[a0][k][0],zall[b0][k][0]; c=dual.contrast(a1,b1); key=(name,k); contrasts.setdefault(key,[]).append(c)
                y,g=a1['labels'],a1['groups']; d=np.abs(a1['pred'].astype(float)-y)-np.abs(b1['pred'].astype(float)-y); deltas.setdefault(key,[]).append(d)
                for rr in ord17.region_diagnostics(a1,b1): regions.append(dict(comparison=name,job=j,rule=k,**rr))
                for q in np.unique(g): videos.append(dict(comparison=name,job=j,rule=k,group=str(q),n=int((g==q).sum()),gain=float(d[g==q].mean())))
    stats={k:{m:{n:dict(mean=float(np.mean([r[n] for r in rows if r['rule']==k and r['model']==m])),sd=float(np.std([r[n] for r in rows if r['rule']==k and r['model']==m],ddof=1))) for n in v15.both_metrics(ref['pred'],ref['labels'])} for m in ('v34a','v171em','v17')} for k in RULES}
    result={name:{k:aggregate(deltas[name,k],contrasts[name,k],ref['groups']) for k in RULES} for name in pairs}
    for k in RULES:
        require(np.allclose(np.stack(deltas['em_vs_scalar',k])+np.stack(deltas['cdf_increment',k]),np.stack(deltas['full_vs_scalar',k]),atol=1e-12,rtol=0),'Additive decomposition failed')
    m=result['em_vs_scalar']['single']; passed=bool(m['mae_gain']>=.01 and m['positive_seeds']==3 and m['metric_gains']['Non0_acc_2']>=-.01 and m['metric_gains']['Corr']>=-.01)
    for name,table in [('summary.csv',rows),('region_diagnostics.csv',regions),('video_gains.csv',videos)]:
        with (out/name).open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    atomic(out/'report.json',dict(status='complete',protocol=PROTOCOL,aggregate=result,contrasts={name:{k:dict(zip(JOBS,contrasts[name,k])) for k in RULES} for name in pairs},three_seed_stats=stats,screen=SCREEN,em_pass_screen=passed,original_test_release=False,limitations=['D previously inspected; retrospective mechanism diagnostic only.','EM vs scalar changes output parameterization; CDF increment isolates training loss with identical seven-bin architecture and initialization.','EM probabilities not uniquely identified by expectation MSE; no calibrated uncertainty claim.','Conditional video CI excludes population seed variability; Smooth5 supplementary.']))
    print('V171_AGGREGATE',result,'V171_EM_SCREEN',passed,flush=True); print('V171_COMPLETE',flush=True)


def self_test():
    ord17.self_test(); centers=torch.arange(-3.,4.); y=torch.tensor([-2.7,0.,1.8]); logits=torch.randn(3,7,requires_grad=True); p=logits.softmax(-1); pred=(p*centers).sum(-1); mse,rps=objective(pred,p,y,centers)
    g=torch.autograd.grad(mse,logits,retain_graph=True)[0]; ref=torch.autograd.grad(torch.nn.functional.mse_loss(pred,y),logits)[0]
    require(torch.equal(g,ref) and not rps.requires_grad and rps>=0,'MSE-only gradient invariant failed'); print('V171_SELF_TEST_PASS',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='mode',required=True); sub.add_parser('self-test'); q=sub.add_parser('prepare')
    for k in ('data','bert-path','prior','ordinal-prior','out'):q.add_argument('--'+k,required=True)
    q=sub.add_parser('smoke'); q.add_argument('--out',required=True); q.add_argument('--device',type=int,required=True)
    for mode in ('train','replay','score'):
        q=sub.add_parser(mode); q.add_argument('--out',required=True); q.add_argument('--job',choices=JOBS,required=True); q.add_argument('--device',type=int,required=True)
    for mode in ('lock-training','release','merge'):
        q=sub.add_parser(mode); q.add_argument('--out',required=True)
    a=p.parse_args()
    if a.mode=='self-test':self_test()
    else:{'prepare':prepare,'smoke':smoke,'train':train,'lock-training':lock_training,'replay':lambda a:score(a),'release':release,'score':lambda a:score(a,True),'merge':merge}[a.mode](a)

if __name__=='__main__':main()

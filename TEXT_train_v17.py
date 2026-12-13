"""V17 fixed ordinal sentiment distribution regression, three strict D-fold seeds.
Primary rule Single; Smooth5 diagnostic. No original Valid/Test, no MOSEI.
Only final linear layer and loss changed; baseline V163 is archived, not retrained.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import TEXT_train_v163 as base
import TEXT_train_v161 as dual
import TEXT_train_v15 as v15
import TEXT_determinism_audit_v162 as det
import TEXT_train_v3 as tr
import TEXT_utility_audit_v7 as v7
from TEXT_valid_audit import seed_all, sha256, metric_dict
from core.metric import MetricsTop
from core.scheduler import get_scheduler

JOBS = {'s18a': 18, 's1111': 1111, 's1112': 1112}
RULES = ('single', 'smooth5')
EPOCHS = 200
PARAMS = v15.PARAMS + 390
PROTOCOL = 'V17 fixed 7-bin OSDR, expectation MSE plus sum squared CDF, strict D three seeds'
PINS = {
    'locked_manifest.json': 'ab8f3de094e7894408ef1c7261785b2574cf07bab42cf9f6a58c9685d7965c2b',
    'report.json': '5c3407ca5ef01bdcbff3d07932ed011878fd975a395a42c2e10288346e212e16',
    'training_lock.json': 'd8e3b681aafd072d46bc2a32040156bc6fee0e5853ad4b75f3340fb3fd4c7fa2',
    'release.json': 'dfc5542be00bb7c047d3ac3149016f8ebebe0ac31c247ff9be63c6fd99f11b5b',
    'jobs/s18a/outer_report.json': '4d3f9b60bc808faa75858e2000080cd253659be1b29aa37795eeaa919cc875ad',
    'jobs/s1111/outer_report.json': '10d5dcd44f305737c48443d2d40bfc90ae20f2e69693e11c5bbb6d25cffcfbf4',
    'jobs/s1112/outer_report.json': 'ee004d60ce58e60e847279353769a7dbb5dd927aeab43ddae3fcede6c3efc617',
}
require, read, atomic = v15.require, v15.read, v15.atomic
SCREEN = 'Single mean MAE gain >= .01; all three gains > 0; mean Non0 Acc2 and Corr drops <= .01'


def soft_targets(y, centers):
    # Triangular interpolation; exact expectation for labels in [-3,3].
    return (1.0 - (y.reshape(-1, 1) - centers).abs()).clamp_min(0.0)


def cdf(p):
    # Avoid floating CUDA cumsum under strict deterministic algorithms.
    return torch.stack([p[:, :k].sum(dim=1) for k in range(1, 7)], dim=1)


def objectives(p, prob, y, centers):
    reg = F.mse_loss(p.reshape(-1), y.reshape(-1))
    rps = (cdf(prob) - cdf(soft_targets(y, centers))).square().sum(dim=1).mean()
    return reg + rps, reg, rps


class OrdinalHead(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.gate = original.gate
        self.cls_head = original.cls_head
        require(isinstance(self.cls_head[-1], nn.Linear) and self.cls_head[-1].in_features == 64 and self.cls_head[-1].out_features == 1, 'Unexpected original head')
        self.cls_head[-1] = nn.Linear(64, 7)
        self.register_buffer('centers', torch.arange(-3., 4.))
        self.last_prob = None

    def forward(self, text, audio, visual):
        gates = self.gate(torch.cat([text, audio, visual], dim=1))
        fused = gates[:, 0:1]*text + gates[:, 1:2]*audio + gates[:, 2:3]*visual
        self.last_prob = torch.softmax(self.cls_head(fused), dim=-1)
        return (self.last_prob * self.centers).sum(dim=-1, keepdim=True)


def history_root(root):
    root = Path(root)
    for name, h in PINS.items():
        require(sha256(root/name) == h, 'V163 pin mismatch: '+name)
    l, r, t, rel = [read(root/n) for n in ('locked_manifest.json','report.json','training_lock.json','release.json')]
    require(l['protocol'] == base.PROTOCOL and l['jobs'] == base.JOBS and l['epochs'] == EPOCHS and tuple(l['rules']) == RULES and t['strict_pass'] is True and r['strict_pass'] is True and r['status'] == 'complete' and t['manifest_sha256'] == PINS['locked_manifest.json'] and rel['lock_sha256'] == PINS['training_lock.json'], 'Historical protocol mismatch')
    for j in JOBS:
        d = root/'jobs'/j
        require(sha256(d/'training_report.json') == t['reports'][j] and sha256(d/'replay.json') == rel['replays'][j], 'Historical report changed: '+j)
        br = read(d/'training_report.json')
        for name in ('initial.json','environment.json','config.json'):
            require(sha256(d/name) == br['files'][name], 'Historical initialization/config changed')
        cfg = br['config']
        require(cfg['seed'] == JOBS[j] and cfg['job'] == j and cfg['variant'] == 'v34a' and cfg['loss'] == 'mse' and cfg['strict'] is True and cfg['batch_size'] == v15.BATCH and cfg['epochs'] == EPOCHS and cfg['manifest_sha256'] == PINS['locked_manifest.json'], 'Historical training config mismatch')
    return l


def get_lock(out):
    l = read(Path(out)/'locked_manifest.json')
    old = history_root(l['prior'])
    require(l['protocol'] == PROTOCOL and l['git_commit'] == v15.head() and l['jobs'] == JOBS and tuple(l['rules']) == RULES and l['epochs'] == EPOCHS and l['prior_pins'] == PINS and l['fold'] == old['fold'] and l['bert_hashes'] == old['bert_hashes'] and l['screen'] == SCREEN, 'Manifest mismatch')
    require(sha256(l['data']) == l['data_sha256'] == v15.DATA_SHA, 'Data changed')
    return l


def prepare(a):
    old = history_root(a.prior)
    require(sha256(a.data) == v15.DATA_SHA and det.fingerprint_bert(a.bert_path) == old['bert_hashes'], 'Data/BERT changed')
    ma = v15.args_for(a.data, a.bert_path, -1)
    _, _, ids, g = v15.dataset(ma)
    fold = dual.plan_for(ids, g)
    require(fold == old['fold'] and fold['counts'] == dict(fit=850, selection=173, outer=261), 'D fold mismatch')
    for j in JOBS:
        base.verify(Path(a.prior), old, j, weights=False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    (out/'jobs').mkdir()
    atomic(out/'locked_manifest.json', dict(protocol=PROTOCOL, git_commit=v15.head(), jobs=JOBS, rules=RULES, epochs=EPOCHS, screen=SCREEN, prior_pins=PINS, prior=str(Path(a.prior).resolve()), data=str(Path(a.data).resolve()), data_sha256=v15.DATA_SHA, bert_path=str(Path(a.bert_path).resolve()), bert_hashes=old['bert_hashes'], fold=fold))
    get_lock(out)
    print('V17_PREPARE_COMPLETE', fold['counts'], flush=True)


def setup(l, j, device):
    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8' and os.environ.get('PYTHONHASHSEED') == '18', 'Launch environment mismatch')
    require(det.fingerprint_bert(l['bert_path']) == l['bert_hashes'], 'BERT files changed')
    torch.use_deterministic_algorithms(True, warn_only=False)
    seed_all(JOBS[j])
    ma, full, ix = dual.data_plan(l, device)
    ma.seed = JOBS[j]
    torch.cuda.set_device(ma.device_obj)
    env = det.environment(ma.device_obj, True)
    ref = read(Path(l['prior'])/'jobs'/j/'environment.json')
    require(all(env[k] == ref[k] for k in base.ENV_KEYS), 'Environment mismatch: '+str([k for k in base.ENV_KEYS if env[k] != ref[k]]))
    return ma, full, ix, env


def build(l, j, ma):
    seed_all(JOBS[j])
    model = v15.model_for(ma, 'v34a')
    initial = det.full_state(model)
    ref = read(Path(l['prior'])/'jobs'/j/'initial.json')
    require(initial == ref['full_state'], 'Original initialization differs from V163')
    old_state = model.state_dict(keep_vars=True)
    model.cls_head = OrdinalHead(model.cls_head)
    new_state = model.state_dict(keep_vars=True)
    removed = {'cls_head.cls_head.3.weight','cls_head.cls_head.3.bias'}
    require(set(new_state) == set(old_state) | {'cls_head.centers'}, 'Unexpected tensor names')
    require(all(old_state[k] is new_state[k] for k in old_state if k not in removed), 'Shared tensor identity changed')
    require(sum(p.numel() for p in model.parameters() if p.requires_grad) == PARAMS, 'Parameter count mismatch')
    new = det.full_state(model)
    model = model.to(ma.device_obj)
    seed_all(JOBS[j]+300000)
    opt, gp = v15.make_optimizer(model, 'v34a')
    require(gp['bert'] == ref['group_params']['bert'] and gp['other'] == ref['group_params']['other']+390, 'Optimizer groups changed unexpectedly')
    init = dict(baseline_full_state=initial, full_state=new, rng=det.rng_state(ma.device_obj), group_params=gp)
    return model, opt, init


def train_epoch(model, opt, data, y, ma, epoch, smoke=False):
    model.train()
    order = np.random.default_rng(ma.seed+100000+epoch).permutation(len(y))
    starts = list(range(0, len(order), ma.batch_size))
    if smoke: starts = [starts[0], starts[-1]]
    total = np.zeros(3, dtype=np.float64)
    seen = 0
    for start in starts:
        ix = order[start:start+ma.batch_size]
        b, target = tr.make_batch(data, y, ix, ma.device_obj)
        opt.zero_grad(set_to_none=True)
        p = model(**b).reshape(-1)
        losses = objectives(p, model.cls_head.last_prob, target, model.cls_head.centers)
        require(all(torch.isfinite(a) for a in losses), 'Nonfinite OSDR loss')
        losses[0].backward()
        if smoke:
            grad = model.cls_head.cls_head[-1].weight.grad
            require(grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0, 'Ordinal gradient failed')
        opt.step()
        model.cls_head.last_prob = None
        total += np.array([float(a.detach()) for a in losses])*len(ix)
        seen += len(ix)
    return (total/seen).tolist()


def evaluate(model, data, y, ma):
    model.eval()
    ps, qs = [], []
    with tr.validation_routing(model), torch.no_grad():
        for start in range(0, len(y), ma.batch_size):
            ix = np.arange(start, min(start+ma.batch_size, len(y)))
            b, _ = tr.make_batch(data, y, ix, ma.device_obj)
            p = model(**b).reshape(-1)
            ps.append(p.cpu().numpy())
            qs.append(model.cls_head.last_prob.cpu().numpy())
            model.cls_head.last_prob = None
    p, prob = np.concatenate(ps), np.concatenate(qs)
    check_prob(p, prob)
    m = v15.both_metrics(p, y.numpy())
    return m, p, prob


def check_prob(p, prob):
    require(prob.shape == p.shape+(7,) and np.isfinite(prob).all() and np.isfinite(p).all() and np.all(prob>=0) and np.all(prob<=1) and np.allclose(prob.sum(-1), 1., atol=2e-6, rtol=0) and np.allclose((prob*np.arange(-3,4)).sum(-1), p, atol=2e-6, rtol=0), 'Probability/expectation mismatch')


def self_test():
    from model.module_layer import GatedFusion_mlp
    c = torch.arange(-3., 4.)
    y = torch.linspace(-3.,3.,601)
    q = soft_targets(y,c)
    require(torch.allclose(q.sum(1),torch.ones_like(y)) and torch.allclose(q@c,y,atol=1e-6) and ((q>0).sum(1)<=2).all(), 'Soft target invariant failed')
    require(torch.allclose(soft_targets(torch.tensor([-1.7]),c),torch.tensor([[0.,.7,.3,0.,0.,0.,0.]]),atol=1e-6), 'Fractional target failed')
    p = torch.eye(7)
    require(torch.equal(cdf(p),torch.cumsum(p,dim=1)[:,:6]), 'CDF parity failed')
    require(float(objectives(torch.tensor([-3.]),p[:1],torch.tensor([-3.]),c)[0])==0., 'Exact target loss failed')
    require(float((cdf(p[-1:])-cdf(p[:1])).square().sum())==6., 'Ordinal distance failed')
    seed_all(18)
    old = GatedFusion_mlp(128)
    n = sum(p.numel() for p in old.parameters())
    head = OrdinalHead(old)
    require(sum(p.numel() for p in head.parameters())==n+390,'Head parameter delta failed')
    x = [torch.randn(7,128,requires_grad=True) for _ in range(3)]
    pred = head(*x).reshape(-1)
    loss,_,_ = objectives(pred,head.last_prob,c,c)
    loss.backward()
    require(torch.isfinite(loss) and all(t.grad is not None and torch.isfinite(t.grad).all() for t in x) and head.cls_head[-1].weight.grad.abs().sum()>0, 'Gradient test failed')
    check_prob(pred.detach().numpy(),head.last_prob.detach().numpy())
    print('V17_SELF_TEST_PASS',flush=True)


def smoke(a):
    out=Path(a.out); l=get_lock(out); j='s18a'
    ma,full,ix,env=setup(l,j,a.device)
    fit,fy,_,_=v15.subset(*full,ix['fit']); sel,sy,_,_=v15.subset(*full,ix['selection'])
    model,opt,init=build(l,j,ma)
    sch=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS))
    losses=train_epoch(model,opt,fit,fy,ma,1,smoke=True)
    m,p,q=evaluate(model,sel,sy,ma)
    atomic(out/'smoke.json',dict(status='pass',manifest_sha256=sha256(out/'locked_manifest.json'),losses=losses,metrics=m,initial=init,environment=env))
    print('V17_GPU_SMOKE_PASS',losses,flush=True)


def train(a):
    out=Path(a.out); l=get_lock(out); j=a.job; d=out/'jobs'/j
    s=read(out/'smoke.json'); require(s['status']=='pass' and s['manifest_sha256']==sha256(out/'locked_manifest.json'),'GPU smoke missing')
    ma,full,ix,env=setup(l,j,a.device)
    fit,fy,_,_=v15.subset(*full,ix['fit']); sel,sy,si,sg=v15.subset(*full,ix['selection']); del full
    model,opt,init=build(l,j,ma); sch=get_scheduler(opt,SimpleNamespace(n_epochs=EPOCHS))
    if j=='s18a': require(init==s['initial'],'Seed18 initialization differs from smoke')
    d.mkdir(exist_ok=False); atomic(d/'initial.json',init); atomic(d/'environment.json',env)
    cfg=dict(protocol=PROTOCOL,job=j,seed=JOBS[j],manifest_sha256=sha256(out/'locked_manifest.json'),epochs=EPOCHS,batch_size=v15.BATCH,variant='v17',loss='expectation_mse_plus_sum_squared_cdf',strict=True,group_params=init['group_params'],parameters=PARAMS)
    atomic(d/'config.json',cfg)
    curve=[]; preds=[]; probs=[]; best={}
    for e in range(1,EPOCHS+1):
        bl,ol=v15.check_lr(opt,'v34a'); total,reg,rps=train_epoch(model,opt,fit,fy,ma,e)
        m,p,q=evaluate(model,sel,sy,ma); curve.append(m['MAE_exact']); preds.append(p.copy()); probs.append(q.copy())
        vals={'single':curve[-1]}
        if e>=5: vals['smooth5']=float(dual.rolling(curve)[-1])
        det.append(d/'epoch_trace.jsonl',dict(epoch=e,bert_lr=bl,other_lr=ol,train_loss=total,train_mse=reg,train_rps=rps,metrics=m,selection_sha256=det.array_hash(p),prob_sha256=det.array_hash(q),full_state=det.full_state(model),rng=det.rng_state(ma.device_obj)))
        for rule,value in vals.items():
            if rule not in best or value<best[rule]['criterion']:
                best[rule]=dict(epoch=e,criterion=value,metrics=m); tr.atomic_checkpoint(d/(rule+'.pth'),model,e,m,cfg)
        sch.step(); atomic(d/'progress.json',dict(completed_epochs=e,best=best))
        print('V17_EPOCH',j,e,m['MAE_exact'],total,reg,rps,{k:b['epoch'] for k,b in best.items()},flush=True)
    np.savez_compressed(d/'selection_epochs.npz',pred=np.stack(preds),prob=np.stack(probs),labels=sy.numpy(),ids=si,groups=sg)
    for rule,b in best.items(): b['checkpoint_sha256']=sha256(d/(rule+'.pth'))
    files={n:sha256(d/n) for n in ('config.json','initial.json','environment.json','epoch_trace.jsonl','selection_epochs.npz','progress.json')}
    atomic(d/'training_report.json',dict(status='complete',config=cfg,best=best,files=files)); print('V17_TRAIN_COMPLETE',j,flush=True)


def verify(out,l,j):
    d=out/'jobs'/j; r=read(d/'training_report.json'); cfg=read(d/'config.json')
    require(r['status']=='complete' and cfg==r['config'] and cfg['protocol']==PROTOCOL and cfg['job']==j and cfg['seed']==JOBS[j] and cfg['epochs']==EPOCHS and cfg['batch_size']==v15.BATCH and cfg['parameters']==PARAMS and cfg['loss']=='expectation_mse_plus_sum_squared_cdf' and cfg['strict'] is True and cfg['manifest_sha256']==sha256(out/'locked_manifest.json'),'Training config mismatch')
    for n,h in r['files'].items(): require(sha256(d/n)==h,'Training artifact changed: '+n)
    refdir=Path(l['prior'])/'jobs'/j; ref=read(refdir/'initial.json'); init=read(d/'initial.json')
    require(init['baseline_full_state']==ref['full_state'] and init['group_params']==cfg['group_params'] and init['rng']==ref['rng'],'Initialization/RNG mismatch')
    env=read(d/'environment.json'); oldenv=read(refdir/'environment.json'); require(all(env[k]==oldenv[k] for k in base.ENV_KEYS),'Environment changed')
    h=det.lines(d/'epoch_trace.jsonl'); oldh=det.lines(refdir/'epoch_trace.jsonl'); z=dual.load_npz(d/'selection_epochs.npz')
    br=read(refdir/'training_report.json'); require(sha256(refdir/'epoch_trace.jsonl')==br['files']['epoch_trace.jsonl'],'Historical schedule changed')
    require([x['epoch'] for x in h]==list(range(1,EPOCHS+1)) and len(oldh)==EPOCHS and z['pred'].shape==(EPOCHS,173),'Incomplete training')
    check_prob(z['pred'],z['prob'])
    for x,b,p,q in zip(h,oldh,z['pred'],z['prob']):
        require(all(x[k]==b[k] for k in ('epoch','bert_lr','other_lr')),'Historical LR mismatch')
        require(abs(x['train_loss']-x['train_mse']-x['train_rps'])<1e-5 and min(x['train_mse'],x['train_rps'])>=0,'Loss decomposition mismatch')
        dual.check_array(dict(z,pred=p),l,'selection'); require(det.array_hash(p)==x['selection_sha256'] and det.array_hash(q)==x['prob_sha256'],'Selection hash mismatch')
        require(v15.both_metrics(p,z['labels'])==x['metrics'],'Selection metric mismatch')
    ch=dual.choices([x['metrics']['MAE_exact'] for x in h]); pr=read(d/'progress.json')
    require(pr['completed_epochs']==EPOCHS and set(r['best'])==set(RULES),'Incomplete selection')
    for rule,b in r['best'].items():
        require({k:b[k] for k in ('epoch','criterion')}==ch[rule] and b['metrics']==h[b['epoch']-1]['metrics'] and pr['best'][rule]=={k:b[k] for k in ('epoch','criterion','metrics')} and sha256(d/(rule+'.pth'))==b['checkpoint_sha256'],'Checkpoint/criterion mismatch')
    return r,h,z


def lock_training(a):
    out=Path(a.out); l=get_lock(out); require(not (out/'training_lock.json').exists(),'Already locked')
    for j in JOBS: verify(out,l,j)
    atomic(out/'training_lock.json',dict(protocol=PROTOCOL,manifest_sha256=sha256(out/'locked_manifest.json'),reports={j:sha256(out/'jobs'/j/'training_report.json') for j in JOBS})); print('V17_TRAINING_LOCK_COMPLETE',flush=True)


def locked(out):
    t=read(out/'training_lock.json'); require(t['protocol']==PROTOCOL and t['manifest_sha256']==sha256(out/'locked_manifest.json') and set(t['reports'])==set(JOBS),'Lock mismatch')
    for j,h in t['reports'].items(): require(sha256(out/'jobs'/j/'training_report.json')==h,'Training report changed')


def replays(out):
    result={}
    for j in JOBS:
        d=out/'jobs'/j; r=read(d/'replay.json'); b=read(d/'training_report.json')['best']
        require(r['job']==j and r['lock_sha256']==sha256(out/'training_lock.json') and set(r['rules'])==set(RULES),'Replay binding mismatch')
        for k,q in r['rules'].items(): require(q['epoch']==b[k]['epoch'] and q['checkpoint_sha256']==b[k]['checkpoint_sha256'] and q['max_abs']==q['prob_max_abs']==0.,'Strict replay failed')
        result[j]=sha256(d/'replay.json')
    return result


def check_release(out):
    r=read(out/'release.json'); require(r['lock_sha256']==sha256(out/'training_lock.json') and r['replays']==replays(out),'Release mismatch')


def score(a, outer=False):
    out=Path(a.out); l=get_lock(out); locked(out); j=a.job; d=out/'jobs'/j
    if outer: check_release(out)
    filename='outer_report.json' if outer else 'replay.json'; require(not (d/filename).exists(),'Already evaluated')
    r,h,z=verify(out,l,j); ma,full,ix,env=setup(l,j,a.device); result={}
    sel,sy,si,sg=v15.subset(*full,ix['selection']); dual.paired(dict(ids=si,groups=sg,labels=sy.numpy()),z)
    for rule,b in r['best'].items():
        model,opt,_=build(l,j,ma); del opt; ck=torch.load(d/(rule+'.pth'),map_location='cpu')
        require(ck['config']==r['config'] and ck['epoch']==b['epoch'] and ck['metrics']==b['metrics'] and ck['epoch_semantics']=='actual completed epoch','Checkpoint metadata mismatch')
        model.load_state_dict(ck['state_dict'],strict=True); del ck
        require(det.full_state(model)==h[b['epoch']-1]['full_state'],'Checkpoint tensor mismatch')
        model.eval().requires_grad_(False); _,p,prob=evaluate(model,sel,sy,ma); e=b['epoch']-1
        diff=float(np.abs(p-z['pred'][e]).max()); pdiff=float(np.abs(prob-z['prob'][e]).max()); require(diff==pdiff==0.,'Strict Selection replay mismatch')
        q=dict(epoch=b['epoch'],checkpoint_sha256=b['checkpoint_sha256'],max_abs=diff,prob_max_abs=pdiff)
        if outer:
            x,y,ids,g=v15.subset(*full,ix['outer']); m,p,prob=evaluate(model,x,y,ma); ar=dict(pred=p,prob=prob,labels=y.numpy(),ids=ids,groups=g); dual.check_array(ar,l,'outer')
            path=d/(rule+'_outer.npz'); np.savez_compressed(path,**ar); q.update(metrics=m,predictions_sha256=sha256(path))
        result[rule]=q; del model
    atomic(d/filename,dict(job=j,lock_sha256=sha256(out/'training_lock.json'),release_sha256=sha256(out/'release.json') if outer else None,rules=result)); print('V17_OUTER_SCORE_COMPLETE' if outer else 'V17_REPLAY_PASS',j,flush=True)


def release(a):
    out=Path(a.out); get_lock(out); locked(out); require(not (out/'release.json').exists(),'Already released')
    atomic(out/'release.json',dict(lock_sha256=sha256(out/'training_lock.json'),replays=replays(out))); print('V17_RELEASE_COMPLETE',flush=True)


def region_diagnostics(basez,z):
    dual.paired(basez,z); y=z['labels'].astype(float); p=z['pred'].astype(float); b=basez['pred'].astype(float); q=z['prob'].astype(float)
    target=np.maximum(1-np.abs(y[:,None]-np.arange(-3,4)),0)
    rps=np.square(np.cumsum(q,axis=1)[:,:6]-np.cumsum(target,axis=1)[:,:6]).sum(1)
    masks=dict(all=np.ones(len(y),bool),negative=y<0,positive=y>0,neutral=y==0,weak=np.abs(y)<=.5,medium=(np.abs(y)>.5)&(np.abs(y)<2),strong=np.abs(y)>=2,strong_negative=y<=-2,strong_positive=y>=2)
    rows=[]
    for name,m in masks.items():
        if not m.any(): continue
        rows.append(dict(region=name,n=int(m.sum()),base_mae=float(np.abs(b[m]-y[m]).mean()),candidate_mae=float(np.abs(p[m]-y[m]).mean()),gain=float((np.abs(b[m]-y[m])-np.abs(p[m]-y[m])).mean()),label_abs=float(np.abs(y[m]).mean()),base_abs=float(np.abs(b[m]).mean()),candidate_abs=float(np.abs(p[m]).mean()),base_bias=float((b[m]-y[m]).mean()),candidate_bias=float((p[m]-y[m]).mean()),candidate_rps=float(rps[m].mean()),candidate_entropy=float((-q[m]*np.log(np.maximum(q[m],1e-30))).sum(1).mean())))
    return rows


def merge(a):
    out=Path(a.out); l=get_lock(out); locked(out); check_release(out); root=Path(l['prior']); old=history_root(root)
    rows=[]; contrasts={}; deltas={k:[] for k in RULES}; region=[]; videos=[]; paired_reference=None
    for j in JOBS:
        d=out/'jobs'/j; bd=root/'jobs'/j; r=read(d/'outer_report.json'); br=read(bd/'outer_report.json')
        require(r['job']==j and r['release_sha256']==sha256(out/'release.json') and r['lock_sha256']==sha256(out/'training_lock.json') and set(r['rules'])==set(RULES),'Outer binding mismatch')
        btr,_,bz=base.verify(root,old,j,weights=False); candidate,_,zsel=verify(out,l,j); b=candidate['best']
        contrasts[j]={}
        for k in RULES:
            q=r['rules'][k]; bq=br['rules'][k]; path=d/(k+'_outer.npz'); bp=bd/(k+'_outer.npz')
            require(q['checkpoint_sha256']==b[k]['checkpoint_sha256'] and q['epoch']==b[k]['epoch'] and q['predictions_sha256']==sha256(path) and q['max_abs']==q['prob_max_abs']==0.,'Candidate outer changed')
            require(br['release_sha256']==PINS['release.json'] and bq['checkpoint_sha256']==btr['best'][k]['checkpoint_sha256'] and bq['epoch']==btr['best'][k]['epoch'] and bq['predictions_sha256']==sha256(bp),'Baseline outer changed')
            z=dual.load_npz(path); bzouter=dual.load_npz(bp); dual.check_array(z,l,'outer'); dual.check_array(bzouter,l,'outer'); dual.paired(bzouter,z); check_prob(z['pred'],z['prob'])
            if paired_reference is None: paired_reference=z
            else: dual.paired(paired_reference,z)
            m=v15.both_metrics(z['pred'],z['labels']); bm=v15.both_metrics(bzouter['pred'],bzouter['labels']); require(m==q['metrics'] and bm==bq['metrics'],'Outer metric mismatch')
            contrasts[j][k]=dual.contrast(bzouter,z)
            for model,metric,epoch in [('v34a',bm,bq['epoch']),('v17',m,q['epoch'])]: rows.append(dict(job=j,seed=JOBS[j],rule=k,model=model,epoch=epoch,**metric))
            for part,ref,cur in [('outer',bzouter,z),('selection',dict(bz,pred=bz['pred'][bq['epoch']-1]),dict(zsel,pred=zsel['pred'][q['epoch']-1],prob=zsel['prob'][q['epoch']-1]))]:
                for rr in region_diagnostics(ref,cur): region.append(dict(job=j,rule=k,part=part,**rr))
            y=z['labels']; g=z['groups']; delta=np.abs(bzouter['pred'].astype(float)-y)-np.abs(z['pred'].astype(float)-y); deltas[k].append(delta)
            for group in np.unique(g): videos.append(dict(job=j,rule=k,group=str(group),n=int((g==group).sum()),gain=float(delta[g==group].mean())))
    stats={}; aggregate={}
    for k in RULES:
        stats[k]={}
        for model in ('v34a','v17'):
            selected=[r for r in rows if r['rule']==k and r['model']==model]; stats[k][model]={m:dict(mean=float(np.mean([r[m] for r in selected])),sd=float(np.std([r[m] for r in selected],ddof=1))) for m in contrasts['s18a'][k]['metric_gains']}
        gain=np.stack(deltas[k]).mean(0); aggregate[k]=dict(mae_gain=float(gain.mean()),conditional_video_ci=v7.interval(gain,g),positive_seeds=int(sum(contrasts[j][k]['mae_gain']>0 for j in JOBS)),metric_gains={m:float(np.mean([contrasts[j][k]['metric_gains'][m] for j in JOBS])) for m in contrasts['s18a'][k]['metric_gains']})
    main=aggregate['single']; screen=bool(main['mae_gain']>=.01 and main['positive_seeds']==3 and main['metric_gains']['Non0_acc_2']>=-.01 and main['metric_gains']['Corr']>=-.01)
    for name,table in [('summary.csv',rows),('region_diagnostics.csv',region),('video_gains.csv',videos)]:
        with (out/name).open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    atomic(out/'report.json',dict(status='complete',protocol=PROTOCOL,contrasts=contrasts,three_seed_stats=stats,aggregate=aggregate,screen=SCREEN,pass_screen=screen,shortlist=['v17'] if screen else [],original_test_release=False,limitations=['Previously inspected D fold; diagnostic only.','One fixed head/loss bundle; no attribution to either component alone.','CDF targets encode one continuous label, not calibrated annotator uncertainty.','Three seeds share videos; conditional video CI excludes seed-population uncertainty.','Smooth5 is supplementary, never substitutes for Single gate.']))
    print('V17_AGGREGATE',aggregate,'V17_SCREEN',screen,flush=True); print('V17_COMPLETE',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='mode',required=True); sub.add_parser('self-test')
    q=sub.add_parser('prepare')
    for k in ('data','bert-path','prior','out'): q.add_argument('--'+k,required=True)
    q=sub.add_parser('smoke'); q.add_argument('--out',required=True); q.add_argument('--device',type=int,required=True)
    for mode in ('train','replay','score'):
        q=sub.add_parser(mode); q.add_argument('--out',required=True); q.add_argument('--job',choices=JOBS,required=True); q.add_argument('--device',type=int,required=True)
    for mode in ('lock-training','release','merge'):
        q=sub.add_parser(mode); q.add_argument('--out',required=True)
    a=p.parse_args()
    if a.mode=='self-test': self_test()
    else: {'prepare':prepare,'smoke':smoke,'train':train,'lock-training':lock_training,'replay':lambda a:score(a),'release':release,'score':lambda a:score(a,True),'merge':merge}[a.mode](a)


if __name__=='__main__': main()

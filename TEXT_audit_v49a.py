"""Read-only qualitative audit of adjacent utterance evidence. Train-derived D/E only.
No model, training, checkpoint update, Test access or candidate release.
Run from TEXT-audit. The trusted local historical pickle is hash-verified first.
"""
from pathlib import Path
import hashlib,json,pickle
import numpy as np
ROOT=Path.cwd(); V27=ROOT/'audit_outputs/v27_mosi_eaca_polarity_boundary';V28=ROOT/'audit_outputs/v28_mosi_eaca_full_train'
SEEDS=('s18a','s1111','s1112')
V27_PIN='f45c3c2de0df27d5fa4b2fd4a591ae2c5b605bc0c5be5fba82002641fefe2459'
V28_PIN='6771dac9faf2333ec3713282ae52b62212a809220681187ef97f4349c4f036a8'
def require(x,m):
    if not x:raise RuntimeError(m)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def js(p):return json.loads(p.read_text())
def nz(p,y):return ((p>0)!=(y>0))&(y!=0)
def load(f,stage):
    require(sha(V27/'report.json')==V27_PIN,'V27 report hash');report=js(V27/'report.json');root=V27/f;b=report['bindings'][f]
    require(sha(root/'training_lock.json')==b['lock'] and sha(root/'locked_manifest.json')==b['manifest'],'Historical fold hash')
    lock=js(root/'training_lock.json');l=js(root/'locked_manifest.json');z=[];p=[]
    for s in SEEDS:
        j='shared_pbr_'+s;d=root/'jobs'/j;r=js(d/'training_report.json');best=r['best']['single']
        require(sha(d/'training_report.json')==lock['reports'][j] and r['status']=='complete','History hash')
        if stage=='outer':
            require(sha(d/'outer_report.json')==b['outer_reports'][j],'Outer report hash');rr=js(d/'outer_report.json')['rules']['single'];path=d/'single_outer.npz';require(sha(path)==rr['predictions_sha256'] and rr['epoch']==best['epoch'] and rr['max_abs']==0.,'Outer prediction hash')
        else:path=d/'selection_epochs.npz';require(sha(path)==r['files']['selection_epochs.npz'],'Selection prediction hash')
        with np.load(path,allow_pickle=False) as a:
            z.append({k:a[k] for k in ('ids','groups','labels')});p.append(a['pred'] if stage=='outer' else a['pred'][best['epoch']-1])
    require(all(all(np.array_equal(z[0][k],a[k]) for k in z[0]) for a in z),'Seed ID mismatch')
    ids=z[0]['ids'];g=z[0]['groups'];y=z[0]['labels'].astype(float).reshape(-1);p=np.stack(p).astype(float)
    require(len(y)==l['fold']['counts'][stage] and set(g)==set(l['fold']['groups'][stage]) and p.shape==(3,len(y)) and np.isfinite(p).all(),'Fold mismatch')
    return ids,g,y,p

def neighbors(ids,g,p):
    ix={str(i):j for j,i in enumerate(ids)};require(len(ix)==len(ids),'Duplicate ID')
    nb=[]
    for j,i in enumerate(ids):
        v,t=str(i).rsplit('$_$',1);require(v==str(g[j]) and t.isdigit(),'Unexpected segment ID')
        n=[ix.get(f'{v}$_${int(t)+d}') for d in (-1,1)];nb.append(n)
    n=np.column_stack([p[:,[a for a in n if a is not None]].mean(1) if any(a is not None for a in n) else p[:,j] for j,n in enumerate(nb)])
    covered=np.array([any(a is not None for a in n) for n in nb]);eligible=(abs(p)<=.5)&covered
    # Exploratory fixed diagnostic only. Projection preserves the native rounded class.
    q=np.where(eligible,np.clip(p+.2*(n-p),-.5,.5),p)
    require(np.array_equal(np.round(p),np.round(q)),'Rounded class changed')
    return nb,q,eligible

def choose(ids,g,y,p,q,nb,stage):
    w=nz(p,y);w2=nz(q,y);fix=w&~w2;new=~w&w2;gain=(abs(p-y)-abs(q-y)).mean(0);old=abs(p-y).mean(0)
    covered=np.array([any(a is not None for a in n) for n in nb]);used=set();ans=[]
    def take(name,mask,score):
        ii=[i for i in np.flatnonzero(mask&covered) if i not in used]
        if ii:
            i=min(ii,key=lambda i:(-float(score[i]),str(ids[i])));used.add(i);ans.append((name,i))
    if stage=='outer':
        take('context_fixed',fix.any(0),fix.sum(0)+0.01*gain)
        take('context_new_error',new.any(0),new.sum(0)-0.01*gain)
        take('common_weak_wrong_unrepaired',w.all(0)&w2.all(0)&(abs(y)<=1),old)
        take('strong_correct_underestimated',(abs(y)>2)&~w.any(0)&(abs(p).mean(0)<abs(y)),abs(y)-abs(p).mean(0))
    else:take('selection_context_new_error',new.any(0),new.sum(0)-0.01*gain)
    return ans

def clean(x,n=190):
    if isinstance(x,bytes):x=x.decode('utf8',errors='replace')
    if isinstance(x,(list,tuple,np.ndarray)):x=' '.join(map(str,np.asarray(x).reshape(-1)))
    x=' '.join(str(x).split());return x[:n]+('…' if len(x)>n else '')
def decode(row,vocab):
    a=np.asarray(row);require(a.ndim==2 and a.shape[0]==3,'Token shape');a=a[:,:50];active=a[0,a[1]>0];require(np.all(np.isfinite(active)) and np.all(active==active.astype(int)) and np.all((active>=0)&(active<len(vocab))),'Token IDs')
    t=[vocab[int(i)] for i in active];return clean(' '.join(x for x in t if x not in ('[CLS]','[SEP]','[PAD]')).replace(' ##',''),190)
def read_data():
    path=V28/'locked_manifest.json';require(sha(path)==V28_PIN,'V28 manifest hash');m=js(path);data=Path(m['data']);vocab=Path(m['bert_path'])/'vocab.txt'
    require(sha(data)==m['data_sha256'] and sha(vocab)==m['bert_hashes']['vocab.txt'],'Dataset/tokenizer hash')
    # Trusted, fingerprinted dataset container; only Train records are accessed.
    with open(data,'rb') as f:train=pickle.load(f)['train']
    idx={str(x):j for j,x in enumerate(train['id'])};require(len(idx)==1284,'Train membership')
    return train,idx,vocab.read_text(encoding='utf8').splitlines()
def main():
    train,idx,vocab=read_data();labels=np.asarray(train['regression_labels']).reshape(-1).astype(float)
    print('=== V49A_RESULT_BEGIN ===');print('DIAGNOSTIC_ONLY train-derived D/E; no GPU, no Test, no fitting; max 10 illustrative samples')
    for stage in ('outer','selection'):
        for f in ('D','E'):
            ids,g,y,p=load(f,stage);require(all(str(i) in idx for i in ids),'Train IDs');jj=[idx[str(i)] for i in ids];require(np.allclose(labels[jj],y,rtol=0,atol=1e-6),'Label mismatch')
            nb,q,eligible=neighbors(ids,g,p);w=nz(p,y);w2=nz(q,y);gain=(abs(p-y)-abs(q-y)).mean(1)
            print('GROUP',f,stage,'support',eligible.sum(1).tolist(),'MAE_gain',np.round(gain,6).tolist(),'fix/new',int((w&~w2).sum()),int((~w&w2).sum()))
            for name,i in choose(ids,g,y,p,q,nb,stage):
                j=idx[str(ids[i])];print('CASE',f,stage,name,'ID',ids[i],'y',round(float(y[i]),3),'native',np.round(p[:,i],2).tolist(),'context',np.round(q[:,i],2).tolist())
                print('  CUR',clean(train['raw_text'][j]));print('  RES',decode(train['text_residual_bert'][j],vocab));print('  AUD',decode(train['audio_clue_bert'][j],vocab));print('  VIS',decode(train['visual_clue_bert'][j],vocab))
                for key,k in zip(('PRE','NEXT'),nb[i]):
                    if k is None:print(' ',key,'(missing)')
                    else:print(' ',key,clean(train['raw_text'][idx[str(ids[k])]]),'pred',np.round(p[:,k],2).tolist())
    print('=== V49A_RESULT_END ===')
if __name__=='__main__':main()

"""Evaluate saved unfused adapters on frozen token IDs using the original scoring functions.
This command loads the 31B model. It does not train, generate text, or execute tools.
"""
import argparse
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path
from reproduce import ROOT, read, verify


def verify_model(path, identity):
    for entry in identity['files']:
        p=path/entry['file']
        if not p.is_file() or p.stat().st_size!=entry['bytes']:
            raise ValueError('Model file missing or wrong size: '+entry['file'])
        h=hashlib.sha256()
        with p.open('rb') as stream:
            for block in iter(lambda:stream.read(16*1024*1024),b''):h.update(block)
        if h.hexdigest()!=entry['sha256']:
            raise ValueError('Model hash mismatch: '+entry['file'])


def verify_environment():
    actual={}
    for line in (ROOT/'requirements.lock.txt').read_text().splitlines():
        if not line or line.startswith('#'):continue
        name,want=line.split('==');got=importlib.metadata.version(name);actual[name]=got
        if got!=want:raise ValueError(f'Runtime mismatch: {name} {got}, expected {want}')
    return actual


def adapter_arrays(path, model, support):
    mx=support.mx
    arrays=mx.load(str(path))
    keys=[f'L{i}.{kind}' for i in range(30,41) for kind in ('o_proj','down_proj')]
    if set(arrays)!={k+'.'+suffix for k in keys for suffix in ('A','B')}:
        raise ValueError('Unexpected adapter keys')
    originals={};ab={}
    for key in keys:
        layer,kind=key.split('.')
        parent=getattr(support._inner(model).layers[int(layer[1:])], 'self_attn' if kind=='o_proj' else 'mlp')
        base=getattr(parent,kind)
        if getattr(base,'bits',None)!=4:raise ValueError('Expected original 4-bit writer')
        outdim,packed=base.weight.shape;indim=packed*32//base.bits
        A,B=arrays[key+'.A'],arrays[key+'.B']
        if A.shape!=(4,indim) or B.shape!=(outdim,4) or A.dtype!=mx.bfloat16 or B.dtype!=mx.bfloat16:
            raise ValueError('Adapter shape/dtype mismatch: '+key)
        originals[key]=(parent,kind,base);ab[key]=(A,B)
    return originals,ab


def install(originals,ab,support):
    for key,(parent,name,base) in originals.items():
        A,B=ab[key];setattr(parent,name,support.LoRAWrap(base,A,B))


def restore(originals,support):
    support.mx.synchronize()
    for parent,name,base in originals.values():setattr(parent,name,base)


def score_case(model,row,support):
    lp=support._log_softmax_np(support.final_logits(model,row['prefix_ids'])[None,:])[0]
    if row['kind']=='label':return support.label_score(lp,row['injected_ids'],row['true_ids'])
    return support.cap_score(lp,row['answer_ids'],row['distractor_ids'])


def discrepancy(got,want,kind,tol=1e-3):
    fields=('ell','g') if kind=='label' else ('g',)
    delta=max(abs(got[k]-want[k]) for k in fields)
    same_top=kind=='label' or got['top1']==want['top1']
    # Different guards use >0 and <0, so preserve all three signs, including exact ties.
    same_preference=(kind!='label' or
                     ((got['ell']>0)-(got['ell']<0))==((want['ell']>0)-(want['ell']<0)))
    return {'max_abs_difference':delta,'top1_matches':same_top,
            'label_preference_matches':same_preference,
            'matches':delta<=tol and same_top and same_preference}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',required=True,type=Path)
    ap.add_argument('--suite',choices=['ft2-development','ft2-heldout','multitask'],required=True)
    ap.add_argument('--out',required=True,type=Path,help='New JSON output path; never overwrite')
    ap.add_argument('--controls',action='store_true',help='Also recompute all 20 FT2 random controls; development suite only')
    args=ap.parse_args()
    if args.controls and args.suite!='ft2-development':ap.error('--controls requires --suite ft2-development')
    if args.out.exists():ap.error('Output already exists')
    # Hash all packaged artifacts and model bytes before loading any model.
    verify();runtime=verify_environment();identity=read(ROOT/'data/model-identity.json')
    print('Verifying full base-model hashes...',flush=True)
    verify_model(args.model,identity)
    rows=[r for r in read(ROOT/'data/evaluation.json')['records'] if r['suite']==args.suite]
    result={'status':'incomplete','suite':args.suite,'runtime':runtime,'model_revision':identity['revision'],
            'numeric_tolerance':1e-3,'records':[],'controls':{},'base_model_files_verified':True}
    import model_support as support
    from mlx_lm import load
    model,_=load(str(args.model));model.freeze()
    adapter='multitask' if args.suite=='multitask' else 'ft2'
    originals,ab=adapter_arrays(ROOT/'adapters'/(adapter+'.safetensors'),model,support)
    baselines={};edited={};drift=[]
    try:
        for i,r in enumerate(rows):
            got=score_case(model,r,support);baselines[r['key']]=got
            check=discrepancy(got,r['base'],r['kind'])
            if not check['matches']:drift.append({'case':r['key'],'arm':'base',**check})
            if i%25==0:print('base',i,'/',len(rows),flush=True)
        if drift:
            result['status']='base-reproduction-failed';result['differences']=drift
            raise ValueError('Base scores differ from original; edit evaluation refused')
        install(originals,ab,support)
        for i,r in enumerate(rows):
            got=score_case(model,r,support);edited[r['key']]=got
            check=discrepancy(got,r['edited'],r['kind'])
            if not check['matches']:drift.append({'case':r['key'],'arm':'edited',**check})
            result['records'].append({**r,'base':baselines[r['key']],'edited':got})
            if i%25==0:print('edited',i,'/',len(rows),flush=True)
        restore(originals,support)
        restore_check=score_case(model,rows[0],support)
        if not discrepancy(restore_check,baselines[rows[0]['key']],rows[0]['kind'],tol=0)['matches']:
            raise ValueError('Base restore identity failed')
        if args.controls:
            recorded=read(ROOT/'data/random-controls.json')
            target={k:2*support.frob_BA(support.np.array(A.astype(support.mx.float32)),support.np.array(B.astype(support.mx.float32))) for k,(A,B) in ab.items()}
            control_rows=[r for r in rows if (r['group']=='E2' and r['cell']=='U') or r['kind']=='capability']
            for i in range(20):
                name='ft2-rand'+str(i);rng=support.control_rng(name);random_ab={}
                for key,(A,B) in ab.items():
                    a,b=support.random_lora(rng,B.shape[0],A.shape[1],target[key])
                    random_ab[key]=(support.mx.array(a).astype(support.mx.bfloat16),support.mx.array(b).astype(support.mx.bfloat16))
                errors=[abs(2*support.frob_BA(support.np.array(a.astype(support.mx.float32)),support.np.array(b.astype(support.mx.float32)))/target[k]-1) for k,(a,b) in random_ab.items()]
                if max(errors)>1e-4:raise ValueError('Random control norm mismatch: '+name)
                install(originals,random_ab,support);scores={'E2':{},'K':{},'CONTESTED':{}}
                for r in control_rows:
                    got=score_case(model,r,support);scores[r['group']][r['id']]=got
                    check=discrepancy(got,recorded[name]['scores'][r['group']][r['id']],r['kind'])
                    if not check['matches']:drift.append({'case':r['key'],'arm':name,**check})
                result['controls'][name]={'scores':scores,'frob_rel_err_max':max(errors)}
                restore(originals,support)
                got=score_case(model,rows[0],support)
                if not discrepancy(got,baselines[rows[0]['key']],rows[0]['kind'],tol=0)['matches']:raise ValueError('Control restore failed')
                print('control',i+1,'/20',flush=True)
        result['differences']=drift
        result['status']='reproduced' if not drift else 'numerical-differences'
    except Exception as exc:
        result['error']=str(exc)
        raise
    finally:
        restore(originals,support)
        with args.out.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False)
    print(result['status'])
    if result['status']!='reproduced':raise SystemExit(1)


if __name__=='__main__':main()

"""Experiment routines isolated from the cluster launchers for use with NumPy arrays."""
import hashlib
import json
from collections import defaultdict

import numpy as np

REPS = 20

def check(ok, why):
    if not ok:
        raise ValueError(why)


def maxsim(query, page):
    """Return total score and one maximizing row per unpadded query position."""
    sim = np.asarray(query, dtype=np.float32) @ np.asarray(page, dtype=np.float32).T
    check(sim.ndim==2 and min(sim.shape)>0 and np.isfinite(sim).all(), "invalid similarity matrix")
    return sim.max(1).sum(dtype=np.float64), sim.argmax(1)


def pixel_contrast(target_score, control_scores, query_length):
    """Mean of two control scores minus target score, normalized by query length."""
    check(len(control_scores)==2 and query_length>0, "two controls and a positive length required")
    return (np.mean(control_scores)-target_score)/query_length

def derange(ix,rng):
    ix=np.asarray(ix)
    check(len(ix)>=2,'Singleton')
    for _ in range(1000):
        other=rng.permutation(ix)
        if np.all(other!=ix):return other
    raise RuntimeError('Derangement generation failed')

def group(m):
    ids=m['token_ids'];g=m['groups']
    s=g['structural']; content=g['content']
    check(content and s and sorted(s+content)==list(range(len(ids))),'Invalid query partition')
    check(sorted(g['prefix']+g['suffix']+g['expansion'])==sorted(s),'Invalid template')
    return (len(content),tuple(tuple(ids[i] for i in g[k]) for k in ('prefix','suffix','expansion')))

def swap(F,S,donor):
    # Keep the archived rounding residual fixed. Equal structural vectors give exact identity.
    return F+(S[donor]-S)

def compare(meta,qs,scores,model,d,reps=REPS):
    qids=meta['query_ids'];docs=meta['doc_ids'];n=len(qids)
    F,C,S=[scores[g].astype(np.float64) for g in ('all','content','structural')]
    check(all(x.shape==(n,len(docs)) and np.isfinite(x).all() for x in [F,C,S]),'Bad scores')
    check(np.allclose(F,C+S,atol=1e-4,rtol=1e-5),'Score partition mismatch')
    check(np.array_equal(F,swap(F,S,np.arange(n))),'Self swap failed')
    strata=defaultdict(list)
    for i,q in enumerate(qids):strata[group(qs[q]['meta'])].append(i)
    pools=[g for g in strata.values() if len(g)>1]
    valid=np.zeros(n,bool);poolsize=np.ones(n,int)
    for ix in pools:valid[ix]=True;poolsize[ix]=len(ix)
    check(valid.any(),'No matched queries')
    ties=np.argsort(np.asarray(docs),kind='stable')
    def ranks(A):return ties[np.argsort(-A[:,ties],axis=1,kind='stable')]
    grades=np.array([[meta['qrels'][q].get(doc,0) for doc in docs] for q in qids],float)
    k=min(10,len(docs));discount=1/np.log2(2+np.arange(k))
    ideal=np.sort(grades,axis=1)[:,::-1][:,:k]@discount
    check((ideal>0).all() and (grades<=0).any(axis=1).all(),'Missing positives or competitors')
    idx=np.arange(n)
    baseorder=ranks(F)
    pos=np.take_along_axis(grades,baseorder,axis=1)>0
    good=baseorder[idx,pos.argmax(1)]; bad=baseorder[idx,(~pos).argmax(1)]
    def metrics(A,o=None):
        if o is None:o=ranks(A)
        return np.column_stack(((np.take_along_axis(grades,o[:,:k],axis=1)@discount)/ideal,
            A[idx,good]-A[idx,bad],o[:,0]!=baseorder[:,0],A[idx,good]>A[idx,bad]))
    base=metrics(F,baseorder);content=metrics(C);structural=metrics(S)
    seed=int.from_bytes(hashlib.sha256(('vidore-v8|'+model+'|'+d).encode()).digest()[:8],'little')
    rng=np.random.default_rng(seed)
    draws=[];donors=[];diffs=[]
    for _ in range(reps):
        donor=idx.copy()
        for ix in pools:donor[ix]=derange(ix,rng)
        check(np.array_equal(donor!=idx,valid),'Donor selection')
        donors.append(donor)
        A=swap(F,S,donor);draws.append(metrics(A));diffs.append(np.max(abs(A-F),axis=1))
    avg=np.mean(draws,axis=0);delta=base-avg
    rows=[]
    for i,q in enumerate(qids):
        rows.append(dict(model=model,domain=d,query_id=q,n_content=group(qs[q]['meta'])[0],pool=int(poolsize[i]),
          eligible=bool(valid[i]),full_ndcg=base[i,0],content_ndcg=content[i,0],structural_ndcg=structural[i,0],
          relevant=docs[good[i]],competitor=docs[bad[i]],full_margin=base[i,1],
          swap_ndcg=avg[i,0] if valid[i] else None,ndcg_drop=delta[i,0] if valid[i] else None,
          margin_drop=delta[i,1] if valid[i] else None,top1_changed=avg[i,2] if valid[i] else None,
          lost_lead=1-avg[i,3] if valid[i] and base[i,3] else None,
          donor_ids=json.dumps([qids[j[i]] for j in donors]) if valid[i] else None))
    draws=np.array(draws)
    z=dict(model=model,domain=d,n=n,matched=int(valid.sum()),singletons=int((~valid).sum()),seed=seed,reps=reps,
        full_ndcg=base[valid,0].mean(),content_ndcg=content[valid,0].mean(),structural_ndcg=structural[valid,0].mean(),
        swapped_ndcg=avg[valid,0].mean(),ndcg_drop=delta[valid,0].mean(),margin_drop=delta[valid,1].mean(),
        top1_changed=avg[valid,2].mean(),max_swap_score_delta=float(np.max(diffs)),
        randomization_sd=np.std(draws[:,valid,0].mean(1),ddof=1))
    return rows,z

def replacement(sim,m,cells,grid):
    # Match indexed_scores visual center membership. Tied surviving maxima imply zero loss.
    h,w=m['grid_h'],m['grid_w']
    rr,cc=np.divmod(np.arange(h*w),w)
    ix=np.minimum(grid-1,((rr+.5)*grid/h).astype(int))*grid+np.minimum(grid-1,((cc+.5)*grid/w).astype(int))
    visual=np.asarray(m['visual_rows'],int)
    mask=np.zeros(sim.shape[1],bool);mask[visual[np.isin(ix,cells)]]=True
    check((~mask).any(),'No surviving embedding')
    win=sim.argmax(axis=1)
    survivor=np.flatnonzero(~mask)[sim[:,~mask].argmax(axis=1)]
    rows=np.arange(len(sim))
    peak=sim[rows,win].astype(float);after=sim[rows,survivor].astype(float)
    loss=peak-after
    check((loss>=0).all() and np.isfinite(loss).all(),'Bad substitute score')
    return dict(n_positions=len(rows),winner_removed=mask[win].tolist(),loss=loss.tolist(),
      best_surviving_rank=(1+(sim>after[:,None]).sum(axis=1)).tolist(),
      substitute_visual=np.isin(survivor,visual).tolist(),winner_id=win.tolist(),survivor_id=survivor.tolist())
def order_by_regret(probes,k):
    # Rows = fixed unit probes, columns = original visual vectors. Start near the mean.
    j=int(probes.mean(0).argmax());best=probes.max(1);chosen=[]
    achieved=np.full(len(best),-np.inf)
    for t in range(k):
        chosen.append(j);np.maximum(achieved,probes[:,j],out=achieved)
        if t+1==k:break
        regret=best-achieved;w=int(regret.argmax())
        if regret[w]>0:j=int(probes[w].argmax())
        else:
            unused=np.ones(probes.shape[1],bool);unused[chosen]=False
            j=int(unused.argmax())
    check(len(set(chosen))==k,'duplicate selector')
    return np.asarray(chosen)
def subsets(gram,m,key,ratios):
    # No queries or annotations reach this function. Same native vectors, same budget.
    vis=np.asarray(m['visual_rows']);n=len(vis);h,w=m['grid_h'],m['grid_w']
    check(n==h*w and gram.shape==(n,n) and np.isfinite(gram).all(),'bad grid')
    fixed=np.setdiff1d(np.arange(m['length']),vis)
    norm=np.sqrt(gram.diagonal().clip(1e-12))
    check((norm>.98).all() and (norm<1.02).all(),'norm check')
    k=int(np.ceil(max(ratios)*n))
    probes=gram/norm[:,None]
    anchor=order_by_regret(probes,k)
    # Extra directions probe deviations from the page mean. Keep original vectors only.
    mean=gram.mean(0);den=np.sqrt((norm**2-2*mean+mean.mean()).clip(1e-8))
    centered=(gram-mean[None,:])/den[:,None]
    hybrid=order_by_regret(np.concatenate([probes,centered]),k)
    seq={'support':anchor,'contrast':hybrid}
    for seed in range(3):
        entropy=int.from_bytes(hashlib.sha256((str(seed)+'|'+key).encode()).digest()[:8],'little')
        seq['random'+str(seed)]=np.random.default_rng(entropy).permutation(n)
    result={}
    for r in ratios:
        count=int(np.ceil(r*n))
        # Equal intervals on row-major sequence, snake traversal reduces row-boundary jumps.
        snake=np.arange(n).reshape(h,w);snake[1::2]=snake[1::2,::-1].copy()
        uni=snake.ravel()[((np.arange(count)+.5)*n/count).astype(int)]
        for name,ix in dict(seq,uniform=uni).items():
            keep=np.sort(np.r_[fixed,vis[ix[:count]]]).astype(int)
            check(len(np.unique(keep))==len(fixed)+count,'budget')
            result[name+'_'+str(int(r*100))]=keep
    return result
def describe(case,scores):
    # Queries ordered panel A+/A-/B+/B-. Pages ++,+-,-+,--.
    signs=np.array([r['signs'] for r in case['docs']])
    for j in range(2):
        diff=[];worst=[];noise=[]
        for k,s in enumerate([1,-1]):
            q=case['queries'][2*j+k];check((q['panel'],q['sign'])==(j,s),'order')
            x=scores[2*j+k];pos=signs[:,j]==s
            a,b=[x[mask][np.argsort(signs[mask,1-j])] for mask in (pos,~pos)]
            diff.extend(a-b);worst.append(a.min()-b.max())
            noise.extend([abs(a[0]-a[1]),abs(b[0]-b[1])])
        deltas=np.array(diff).reshape(2,2)
        yield dict(panel=j,target_margin=float(deltas.mean()),nuisance_abs=float(np.mean(noise)),
            accuracy=float((deltas>0).mean()),ties=float((deltas==0).mean()),
            both=float((deltas.min(0)>0).mean()),strict=int(min(worst)>0),
            strict_1e4=int(min(worst)>1e-4),worst=float(min(worst)),**{'delta'+str(i):x for i,x in enumerate(diff)})

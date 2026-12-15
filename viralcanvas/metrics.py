from collections import Counter
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def norm(x):return np.asarray(x,np.float32)/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def cluster_mean(values,groups,seed=42,bootstrap=1000):
    """Equal-parent macro and bootstrap; sample mean remains explicitly separate."""
    values=np.asarray(values,float);groups=np.asarray(groups);ok=np.isfinite(values);values=values[ok];groups=groups[ok]
    if not len(values):return dict(n=0,parent_groups=0,sample_mean=None,parent_macro=None,parent_macro_CI95=None)
    ug,gi=np.unique(groups,return_inverse=True);v=np.bincount(gi,weights=values)/np.bincount(gi)
    rng=np.random.default_rng(seed);boots=np.array([v[rng.integers(len(v),size=len(v))].mean() for _ in range(bootstrap)])
    return dict(n=len(values),parent_groups=len(ug),sample_mean=float(values.mean()),parent_macro=float(v.mean()),parent_macro_CI95=np.quantile(boots,[.025,.975]).tolist())


def classification(y,p,groups):
    y=np.asarray(y).astype(str);p=np.asarray(p).astype(str);groups=np.asarray(groups)
    if not len(y):return dict(n=0,status='no_eligible_labeled_samples')
    m=cluster_mean(y==p,groups)
    return dict(n=len(y),classes=len(set(y)),parent_groups=m['parent_groups'],accuracy=float(accuracy_score(y,p)),
        macro_f1=float(f1_score(y,p,labels=sorted(set(y)),average='macro',zero_division=0)),
        balanced_accuracy=float(balanced_accuracy_score(y,p)),parent_macro_accuracy=m['parent_macro'],parent_macro_accuracy_CI95=m['parent_macro_CI95'])


def weighted_parent(groups):
    counts=Counter(groups);w=np.array([1/counts[g] for g in groups]);return w/w.mean()


def family_rank(x,labels,parents,query_indices=None,functions=None,same_function=False,device='cpu',batch=128):
    """Exact full-gallery mAP; no sampled negatives or in-parent positives."""
    import torch
    labels=np.asarray(labels);parents=np.asarray(parents);query_indices=np.arange(len(x)) if query_indices is None else np.asarray(query_indices)
    gallery=norm(x);out=[]
    all_x=torch.as_tensor(gallery,device=device);gs=torch.as_tensor(parents,device=device)
    gl=torch.as_tensor(labels,device=device)
    gf=torch.as_tensor(np.asarray(functions),device=device) if functions is not None else None
    for lo in range(0,len(query_indices),batch):
        qi=query_indices[lo:lo+batch];tq=torch.as_tensor(qi,device=device)
        scores=all_x[tq]@all_x.T
        allowed=gs[None]!=gs[tq,None]
        if same_function:
            allowed &= (gf[None]==gf[tq,None])&(gf[tq,None]>=0)
        positives=(gl[None]==gl[tq,None])&allowed
        scores.masked_fill_(~allowed,-float('inf'))
        order=torch.argsort(scores,dim=1,descending=True,stable=True)
        hit=torch.gather(positives,1,order);valid=torch.gather(allowed,1,order)
        npos=positives.sum(1);rank=torch.arange(1,len(x)+1,device=device)[None]
        ap=((hit.cumsum(1)/rank)*hit).sum(1)/npos.clamp_min(1)
        r1=hit[:,:1].any(1);r5=hit[:,:5].any(1);first=torch.where(hit,rank,rank.max()+1).min(1).values
        stats=torch.stack([npos,allowed.sum(1),r1,r5,ap,first],1).cpu().numpy()
        for q,(np_,ng_,r1_,r5_,ap_,first_) in zip(qi,stats):
            out.append(dict(index=int(q),parent_group=int(parents[q]),family=int(labels[q]),eligible=bool(np_),
                positives=int(np_),gallery=int(ng_),r1=float(r1_),r5=float(r5_),mAP=float(ap_),mrr=float(1/first_) if np_ else None))
    return out


def retrieval_summary(rows):
    valid=[r for r in rows if r['eligible']]
    return dict(queries=len(rows),eligible_queries=len(valid),no_positive_queries=len(rows)-len(valid),
        **{key:cluster_mean([r[key] for r in valid],[r['parent_group'] for r in valid]) for key in ['r1','r5','mAP']})


def mean_ci(values,parents):
    out=cluster_mean(values,parents)
    if not len(values):return out
    _,ix=np.unique(parents,return_inverse=True);s=np.bincount(ix,weights=values);n=np.bincount(ix);g=len(n)
    rng=np.random.default_rng(42)
    boot=rng.multinomial(g,np.full(g,1/g),1000)
    out['sample_mean_CI95']=np.quantile((boot@s)/(boot@n),[.025,.975]).tolist()
    return out


def topology_bootstrap(records):
    # One parent draw is shared across all trees. A macro replicate requires
    # positive total quartet weight in each of the represented trees.
    groups=sorted({g for r in records for g in r['parents']})
    gidx={g:i for i,g in enumerate(groups)}
    trees,tree_idx=np.unique([r['tree'] for r in records],return_inverse=True)
    ids=np.full((len(records),max(len(r['parents']) for r in records)),len(groups),dtype=int)
    for j,r in enumerate(records):
        ids[j,:len(r['parents'])]=[gidx[g] for g in r['parents']]
    credit=np.array([r['credit'] for r in records])
    rng=np.random.default_rng(42);overall=[];macro=[];per_tree=[[] for _ in trees]
    for draw in rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),1000):
        weights=np.r_[draw,1][ids].prod(axis=1)
        count=np.bincount(tree_idx,weights=weights,minlength=len(trees))
        value=np.bincount(tree_idx,weights=weights*credit,minlength=len(trees))
        if count.sum():overall.append(value.sum()/count.sum())
        ok=count>0
        for i in np.flatnonzero(ok):per_tree[i].append(value[i]/count[i])
        if ok.all():macro.append(np.mean(value/count))
    def ci(v):return np.quantile(v,[.025,.975]).tolist() if v else None
    return (dict(n=len(records),parent_groups=len(groups),mean=credit.mean(),CI95=ci(overall),valid_bootstraps=len(overall),
                 method='Pigeonhole parent bootstrap shared across trees; product over distinct quartet parents.'),
            dict(CI95=ci(macro),valid_bootstraps=len(macro)),
            {str(t):dict(n=int((tree_idx==i).sum()),CI95=ci(per_tree[i]),valid_bootstraps=len(per_tree[i])) for i,t in enumerate(trees)})

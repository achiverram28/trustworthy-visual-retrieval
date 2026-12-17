"""Verify the release, rebuild paper tables from records, then generate the figures."""
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
import ast
import hashlib
import json
from zipfile import ZipFile
import numpy as np
import pandas as pd
import plots

ROOT,DATA,K = plots.ROOT,plots.DATA,plots.KEY
OUT=ROOT/"tables"
OUT.mkdir(exist_ok=True)
ORDER=["pplx06","pplx9","nemotron4","nemotron8"]
PAIR=K+["doc_id"]

def read(name):
    return pd.read_csv(DATA/(name+".csv.gz"))

def save(frame, name):
    frame.to_csv(OUT/(name+".csv"),index=False,float_format="%.12g")
    print(f"  {name}.csv  ({len(frame)} rows)")

def check_inputs():
    if not __debug__:
        raise RuntimeError("Run without -O to keep validation enabled.")
    for line in (DATA/"SHA256SUMS").read_text().splitlines():
        sha,filename=line.split(maxsplit=1)
        assert hashlib.sha256((DATA/filename).read_bytes()).hexdigest()==sha,filename
    with ZipFile(DATA/"pages.zip") as z:
        docs=[d for c in json.loads(z.read("manifest.json")) for d in c["docs"]]
        assert len(docs)==192
        for doc in docs:
            assert hashlib.sha256(z.read(doc["file"])).hexdigest()==doc["sha"]
    domains=pd.read_csv(DATA/"domains.csv")
    assert domains.shape==(8,5)
    assert list(domains.iloc[:,1:].sum())==[2419,19252,12336,12331]

def retrieval():
    print("Tables 1 and 2: native rankings and structural interventions")
    qrels=read("qrels")
    assert len(qrels)==12336 and not qrels.duplicated(PAIR[1:]).any()
    rel={(dom,q):dict(zip(t.doc_id,t.relevance_grade))
         for (dom,q),t in qrels.groupby(K[1:])}
    ranks=read("ranking")
    assert len(ranks)==9676 and not ranks.duplicated(K).any()
    discount=1/np.log2(np.arange(2,12))
    def ndcg(row):
        docs=ast.literal_eval(row.top10)
        assert len(set(docs))==10 and docs[0]==row.top1
        grades=rel[(row.domain,row.query_id)]
        ideal=sorted(grades.values(),reverse=True)[:10]
        return np.dot(discount,[grades.get(d,0) for d in docs])/np.dot(discount[:len(ideal)],ideal)
    ranks["rebuilt"]=[ndcg(r) for r in ranks.itertuples()]
    np.testing.assert_allclose(ranks.rebuilt,ranks.ndcg10_linear,rtol=0,atol=1e-12)
    native=ranks.groupby("model").rebuilt.agg(["size","mean"]).loc[ORDER]
    assert native["size"].eq(2419).all()
    save(native.reset_index(),"01_native")
    q=read("structural").merge(ranks[K+["rebuilt"]],on=K,validate="1:1")
    assert len(q)==9468 and np.allclose(q.rebuilt,q.full_ndcg)
    q["omission"]=q.full_ndcg-q.content_ndcg
    rows=[]
    for model in ORDER:
        t=q[q.model==model]
        cols=["omission","prefix_ndcg_drop","suffix_ndcg_drop","joint_ndcg_drop"]
        if model.startswith("pplx"):
            assert t.suffix_ndcg_drop.isna().all()
            cols.remove("suffix_ndcg_drop")
        assert t[cols].notna().all().all()
        # Resample connected donor groups jointly, retaining fixed domain weights.
        rng=np.random.default_rng(1973)
        boot=np.zeros((5000,len(cols)))
        for domain,h in t.groupby("domain"):
            blocks=h.groupby("block")
            w=rng.multinomial(len(blocks),np.repeat(1/len(blocks),len(blocks)),size=len(boot))
            boot+=len(h)/len(t)*(w@blocks[cols].sum().to_numpy())/(w@blocks.size().to_numpy())[:,None]
        for col,samples in zip(cols,boot.T):
            lo,hi=np.quantile(samples,[.025,.975])
            rows.append((model,len(t),col,t[col].mean(),lo,hi))
    save(pd.DataFrame(rows,columns=["model","n","intervention","drop","lo","hi"]),"02_structural")
    save(q.groupby(K[:2]).joint_ndcg_drop.agg(["size","mean"]).reset_index(),"02_domains")
    return rel

def evidence():
    print("Table 3: evidence coverage and loss of strict leads")
    e=read("evidence")
    assert len(e)==148032 and not e.duplicated(PAIR+["method"]).any()
    assert e.budget.eq(.2).all() and e.index_sufficiency_loss.eq(0).all()
    assert e.score_reconstruction_error.abs().max()<2.1e-5
    assert e.coverage.notna().sum()==12331*4*3
    p=e[e.coverage.notna() & (e.margin_per_position>0)].copy()
    p["lost"]=(p.index_necessity>=p.margin_per_position).astype(float)
    def aggregate(frame,by):
        # Multiple leading pages for a query get one joint vote per selector.
        q=frame.groupby(K+["method"])[["coverage","lost"]].mean().reset_index()
        return q.groupby(by+["method"]).agg(queries=("lost","size"),
                coverage_pct=("coverage",lambda x:100*x.mean()),
                lead_loss_pct=("lost",lambda x:100*x.mean())).reset_index()
    save(aggregate(p,["model"]),"03_evidence")
    domains=aggregate(p,K[:2])
    m=domains.set_index(K[:2]+["method"]).unstack()
    assert len(m)==32
    assert (m.coverage_pct.spatial_expansion>m.coverage_pct.top5).all()
    assert (m.lead_loss_pct.spatial_expansion<m.lead_loss_pct.top5).all()
    save(domains,"03_domains")
    first=p[p.gold_page_rank==1]
    same=first[first.groupby(PAIR[1:]).model.transform("nunique")==4]
    common=aggregate(same,["model"])
    assert common.queries.eq(940).all()
    save(common,"03_same_page")

def pixels():
    print("Pixel controls, replacement matches and domain holdouts")
    c=pd.read_csv(DATA/"cases.csv")
    s=pd.read_csv(DATA/"status.csv")
    ids=["model","case_id"]
    assert len(s)==384 and not s.duplicated(ids).any()
    assert len(c)==327 and not c.duplicated(ids).any()
    assert set(map(tuple,c[PAIR].values))==set(map(tuple,s[s.status=="pass"][PAIR].values))
    save(s.groupby(["model","domain","status"]).size().reset_index(name="n"),"pixel_status")
    stats=plots.pixel_stats(c)
    assert len(stats.query("metric=='adj' and domain!='all' and mean>0"))==15
    save(stats,"pixel_contrasts")
    r=pd.read_csv(DATA/"replacement.csv").pivot(index=ids,columns="method",values="common_loss")
    c=c.merge(r.reset_index(),on=ids,validate="1:1")
    assert len(c)==327 and c[["top5","spatial_expansion"]].notna().all().all()
    c["substitution"]=c.top5-c.spatial_expansion
    c["coverage"]=c.top5_minus_spatial_coverage
    rows=[]
    for model,g in c.groupby("model"):
        target="top5_minus_spatial_adj"
        errors=[]
        for features in ([],["coverage"],["substitution"]):
            residual=[]
            for domain,test in g.groupby("domain"):
                train=g[g.domain!=domain]
                def design(t):
                    return np.column_stack([np.ones(len(t)),t[features].to_numpy()])
                beta=np.linalg.lstsq(design(train),train[target],rcond=None)[0]
                residual.extend(test[target].to_numpy()-design(test)@beta)
            errors.append(np.mean(np.square(residual)))
        rows.append([model,len(g),g.spatial_expansion.mean(),g.top5.mean(),(g.substitution>0).sum(),
                     errors[0],1-errors[1]/errors[0],1-errors[2]/errors[0]])
    save(pd.DataFrame(rows,columns=["model","n","spatial_loss","top5_loss","top5_larger",
         "baseline_mse","coverage_mse_reduction","substitution_mse_reduction"]),"substitution")

def twins():
    print("Table 4: paired semantic preferences from signed score margins")
    d=read("twins")
    assert len(d)==384 and d.method.eq("native").all()
    assert not d.duplicated(["model","task","view","seed","panel","phrasing"]).any()
    # Within each row, axes are opposing query and distractor state.
    delta=d[["delta0","delta1","delta2","delta3"]].to_numpy().reshape(-1,2,2)
    assert np.isfinite(delta).all() and (delta!=0).all()
    d["correct"]=(delta>0).all(axis=1).sum(1)
    d["same_page"]=((delta[:,0]>0)!=(delta[:,1]>0)).sum(1)
    d["both_wrong"]=(delta<0).all(axis=1).sum(1)
    assert np.array_equal(d.correct,2*d.both)
    d["pairs"]=2
    cols=["pairs","correct","same_page","both_wrong"]
    keys=["model","task","view"]
    t=d.groupby(keys)[cols].sum()
    assert t.pairs.eq(96).all() and (t.pairs==t.iloc[:,1:].sum(axis=1)).all()
    save(t.reset_index(),"04_twins")
    strict=d.groupby(keys+["seed","panel"]).strict.min().groupby(level=[0,1,2]).agg(["sum","size"])
    assert strict["size"].eq(24).all()
    save(strict.reset_index(),"04_strict")
    save(d.groupby(keys+["phrasing"])[cols].sum().reset_index(),"04_phrasing")

def compression(rel):
    print("Table 5: compressed indexes, query weights and storage")
    d,f=plots.index_rows()
    sizes=read("sizes")
    assert len(d)==91922 and not d.duplicated(K+["method"]).any()
    assert d.groupby(K).size().eq(19).all() and d.groupby(K).native_top1.nunique().eq(1).all()
    assert (d.top1.ne(d.native_top1)==d.top1_changed).all()
    assert not ((d.winner_loss<d.gap)&d.top1_changed.eq(1)).any()
    assert np.allclose(d.ndcg-d.delta,d.archive_ndcg,rtol=0,atol=1e-12)
    sizes["selector"]=sizes.method.str.replace(r"random[012]","random",regex=True)
    size=sizes.groupby(["model","domain","selector"]).bytes.mean().groupby(["model","selector"]).sum()
    d["selector"]=d.method.str.replace(r"random[012]","random",regex=True)
    q=d.groupby(K+["selector"])[["ndcg","top1_changed"]].mean().reset_index()
    s=q.groupby(["model","selector"]).agg(n=("ndcg","size"),ndcg=("ndcg","mean"),
                                            changed=("top1_changed","mean"))
    assert s.n.eq(2419).all()
    s["bytes"]=size
    base=s.xs("native",level="selector")
    for field in ["ndcg","bytes"]:
        s[field+"_fraction"]=s[field]/s.index.get_level_values("model").map(base[field])
    save(s.reset_index(),"05_compression")
    for col in ["top1","native_top1"]:
        f[col+"_grade"]=[rel[(r.domain,r.query_id)].get(getattr(r,col),0) for r in f.itertuples()]
    f["lower_grade"]=f.top1_grade<f.native_top1_grade
    f["higher_grade"]=f.top1_grade>f.native_top1_grade
    save(f.groupby("model")[["changed","lower_grade","higher_grade"]].sum().reset_index(),"05_grades")
    save(f.groupby(["model","quartile"]).changed.agg(["size","sum","mean"]).reset_index(),"05_margins")

if __name__=="__main__":
    check_inputs()
    relations=retrieval()
    evidence()
    pixels()
    twins()
    compression(relations)
    plots.pixels()
    plots.routes()
    plots.stability()
    print("PASS: tables and figures regenerated from verified records.")


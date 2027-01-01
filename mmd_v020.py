"""Validate the standard RFF MMD^2 diagnostic on an identified HAR training file.
Usage: python mmd_v020.py --har path/to/uci_har_official_train.csv --out out/v020_validation
Run with --smoke for synthetic verification. No network, predictor or held-out test data.
"""
import os
for k in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[k]="1"
import argparse, csv, json, hashlib, math, platform, shutil
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import rbf_kernel
import splitshiftlab as ssl
from splitshiftlab.core import _rff_embeddings

HASH="e2daefd4dad8823dbb4b2a5e112a4279b1f56eab61cf423921460fc08f2cdbcb"
SEEDS=[42,101,202,303,404]
DIMS=[64,256,1024]

def sha(file):
    h=hashlib.sha256()
    with open(file,"rb") as f:
        for buf in iter(lambda:f.read(1024*1024),b""):
            h.update(buf)
    return h.hexdigest()

def check(condition,message):
    if not condition: raise ValueError(message)

def jsonsave(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def inputs(args):
    if args.smoke:
        gen=np.random.default_rng(0)
        n,d=8*24,12
        group=np.repeat(np.arange(8),24)
        v=gen.normal(size=(n,d))+gen.normal(size=(8,d))[group]*.45
        df=pd.DataFrame(v,columns=[f"feature_{j:03d}" for j in range(d)])
        df["subject"]=[f"subject_{j:02d}" for j in group]
        df["label"]=np.arange(n)%4
        return df,None,1
    check(args.har.is_file(),"Training CSV missing. Check the value of --har.")
    digest=sha(args.har)
    check(digest==HASH,"CSV hash differs from the verified Step 21 HAR training CSV. Use the original unmodified training export.")
    df=pd.read_csv(args.har)
    check(df.shape==(7352,563) and df.subject.nunique()==21 and df.label.nunique()==6,"Wrong HAR file")
    return df,digest,20

def scores(W,Q):
    v=np.sum((W@Q)*W,axis=1)
    check(np.isfinite(v).all() and v.min()>-1e-9,"Non-finite or negative MMD squared")
    return np.maximum(v,0)

def exact_group_kernel(X,gi,G,block=256):
    # Q[g,h] sums all kernels between groups g and h, including diagonal entries.
    order=np.argsort(gi,kind="stable")
    starts=np.r_[0,np.cumsum(np.bincount(gi))[:-1]]
    Y=np.ascontiguousarray(X[order])
    Q=np.zeros((G,G))
    for j in range(0,len(Y),block):
        kernel=rbf_kernel(Y[j:j+block],Y,gamma=1/(2*X.shape[1]))
        np.add.at(Q,gi[order[j:j+block]],np.add.reduceat(kernel,starts,axis=1))
    check(np.allclose(Q,Q.T,atol=1e-7),"Kernel sum asymmetry")
    return (Q+Q.T)/2

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--har",type=Path)
    group.add_argument("--smoke",action="store_true")
    ap.add_argument("--out",type=Path,default=Path("out/v020_validation"))
    args=ap.parse_args()
    df,digest,min_support=inputs(args)
    tag="mmd_smoke_" if args.smoke else "mmd_har_"
    out=args.out/(tag+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    out.mkdir(parents=True)
    shutil.copyfile(__file__,out/"mmd_v020.py")
    feats=[n for n in df.columns if n not in ("label","subject")]
    X=df[feats].to_numpy(dtype=np.float64,copy=True)
    check(np.isfinite(X).all() and not df[['label','subject']].isna().any().any(),"Nonfinite input")
    scale=X.std(axis=0); scale[scale<1e-12]=1
    X=(X-X.mean(axis=0))/scale
    n,d=X.shape
    groups,gi=np.unique(df.subject.to_numpy(),return_inverse=True)
    gi=gi.reshape(-1)
    G=len(groups);k=math.ceil(.25*G)
    counts=pd.crosstab(df.subject,df.label).reindex(index=groups).to_numpy(dtype=np.int64)
    choices=np.array(list(combinations(range(G),k)),dtype=np.int32)
    V=np.zeros((len(choices),G),dtype=np.int64)
    V[np.arange(len(V))[:,None],choices]=1
    held=V@counts
    eligible=np.all((held>=min_support)&(counts.sum(axis=0)-held>=min_support),axis=1)
    check(eligible.all(),"Unexpected class support on the fixed candidate set")
    rows=held.sum(axis=1,keepdims=True)
    W=V/rows-(1-V)/(n-rows)
    check((rows>=2).all() and (n-rows>=2).all(),"Row minimum failed")
    print(f"{n} rows | {d} features | {G} groups | {len(V)} admissible allocations",flush=True)
    print("Computing exact biased RBF MMD squared in blocks ...",flush=True)
    gram=exact_group_kernel(X,gi,G)
    exact=scores(W,gram)
    check(np.ptp(exact)>1e-12,"Exact scores are constant")
    if args.smoke:
        direct=rbf_kernel(X,gamma=1/(2*d))
        T=W[:,gi]
        np.testing.assert_allclose(exact,np.sum((T@direct)*T,axis=1),atol=1e-10,rtol=1e-8)
    winner=int(exact.argmax())
    order=np.argsort(-exact,kind="stable")
    top=max(1,math.ceil(.05*len(V)))
    def ids(i): return [str(groups[j]) for j in choices[i]]
    pool={tuple(int(x) for x in a):i for i,a in enumerate(choices)}
    meta={"mode":"synthetic smoke" if args.smoke else "UCI HAR official train only",
          "csv_sha256":digest,"platform":platform.platform(),"python":platform.python_version(),
          "splitshiftlab":ssl.__version__,"script_sha256":sha(__file__),
          "core_sha256":sha(Path(ssl.__file__).parent/"core.py"),
          "packages":{n:version(n) for n in ("numpy","pandas","scipy","scikit-learn")},
          "n":n,"d":d,"G":G,"k":k,"minimum_class_support":min_support,
          "candidate_count":len(V),"subject_order":groups.tolist(),"top_5pct_count":top,
          "gamma":1/(2*d),"seeds":SEEDS,"dimensions":DIMS,"exact_max":float(exact[winner]),
          "exact_winner":ids(winner),"exact_winner_index":winner,
          "method":"Biased MMD squared including self-pairs. Population standardization on the development pool. Fixed candidate list for exact and RFF scoring. MAE and ranks are descriptive across overlapping partitions. Relative regret is (exact maximum minus exact value at RFF winner) / exact maximum. Top 5% overlap is intersection size divided by ceil(0.05*n_candidates). Ties broken by first candidate for selection. The public API check uses eight sampled candidates only."}
    jsonsave(out/"environment.json",meta)
    details=[];arrays=dict(group_indices=choices,exact_mmd2=exact,exact_group_kernel_sums=gram)
    api_check={}
    for q in DIMS:
        for seed in SEEDS:
            Z=_rff_embeddings(df,feats,seed,q)
            sums=np.zeros((G,q))
            np.add.at(sums,gi,Z)
            approx=scores(W,sums@sums.T)
            arrays[f"rff_{q}_{seed}"]=approx
            pick=int(np.argmax(approx))
            for idx in {0,winner,pick}:
                mask=(V[idx,gi]==1)
                simple=np.sum((Z[mask].mean(axis=0)-Z[~mask].mean(axis=0))**2)
                np.testing.assert_allclose(simple,approx[idx],atol=1e-10,rtol=1e-8)
            error=approx-exact
            idxs=np.argsort(-approx,kind="stable")[:top]
            row=dict(components=q,seed=seed,mean_absolute_error=float(abs(error).mean()),
                     rmse=float(np.sqrt(np.mean(error**2))),spearman=float(spearmanr(exact,approx).statistic),
                     top5pct_overlap=len(np.intersect1d(order[:top],idxs))/top,
                     selected_index=pick,exact_top1_hit=int(pick==winner),
                     exact_rank=int(1+np.count_nonzero(exact>exact[pick])),
                     relative_regret=float((exact[winner]-exact[pick])/exact[winner]),
                     exact_at_selected=float(exact[pick]),approx_at_selected=float(approx[pick]),
                     selected_subjects=" ".join(ids(pick)))
            details.append(row)
            print(f"RFF {q:4} | seed {seed} | MAE {row['mean_absolute_error']:.6f} | rho {row['spearman']:.4f}",flush=True)
            del Z
            if q==256 and seed==42:
                spec=ssl.ProtocolSpec(target="label",group_col="subject",features=tuple(feats),
                                      test_size=.25,min_class_support=min_support,seed=seed)
                result=ssl.shift_stress_split(df,spec,candidates=8,components=q)
                found=tuple(int(j) for j in np.unique(gi[result.test_idx]))
                score=float(result.metadata["approx_mmd_squared"])
                np.testing.assert_allclose(score,approx[pool[found]],atol=1e-10,rtol=1e-8)
                check(result.audit["valid"],"Public API returned an invalid split")
                api_check=dict(valid=True,selected_subjects=ids(pool[found]),approx_mmd2=score,
                               exact_mmd2=float(exact[pool[found]]),candidate_count=8,seed=seed,components=q)
    jsonsave(out/"api_check.json",api_check)
    np.savez_compressed(out/"scores.npz",**arrays)
    det=pd.DataFrame(details)
    det.to_csv(out/"by_seed.csv",index=False)
    metrics=["mean_absolute_error","rmse","spearman","top5pct_overlap","relative_regret","exact_rank"]
    summary=[]
    for q,t in det.groupby("components"):
        rec=dict(components=int(q),seed_count=len(t),top1_hits=int(t.exact_top1_hit.sum()))
        for metric in metrics:
            for qname,value in zip(("q1","median","q3"),np.percentile(t[metric],[25,50,75])):
                rec[metric+"_"+qname]=value
        summary.append(rec)
    pd.DataFrame(summary).to_csv(out/"summary.csv",index=False)
    print("Completed:",len(details),"RFF settings | API score verified")
    print("Evidence ZIP:",shutil.make_archive(str(out),"zip",out))

if __name__=="__main__":
    main()

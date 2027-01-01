"""SplitShiftLab group-feasibility comparison, v1.0. Run as a script.
Python compare_v020.py --har TRAIN.csv --mh MHEALTH.csv --out out
Omit both datasets for a small artificial smoke test. No network or uploads.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
from itertools import combinations
import json
import math
import multiprocessing as mp
from pathlib import Path
import platform
import random
import shutil
import sys
import time
import traceback
import warnings

SEED = 20261207
SOLVERS = ["SplitShiftLab", "HiGHS", "CP-SAT"]
LIMIT = 30
BUDGET = 250000
CAP = 1300000

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for buf in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()

def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf-8")

def load_data(name, path):
    if name == "smoke":
        return pd.DataFrame([(f"P{i}", i//3) for i in range(6) for _ in range(5)],
                            columns=["subject","label"])
    if "official_test" in path.name.lower():
        raise ValueError("Do not use the protected test file.")
    frame = pd.read_csv(path, usecols=["subject","label"])
    if frame.isna().any().any():
        raise ValueError("Missing subject or label in input")
    return frame[["subject","label"]]

def reference(df,k,levels):
    # Independent exhaustive count from a pandas cross-tabulation.
    tab = pd.crosstab(df.subject,df.label)
    labels = [str(v) for v in tab.index]
    if len(set(labels)) != len(labels):
        raise ValueError("Non-unique string representation of group IDs.")
    matrix = tab.to_numpy(dtype=np.int64)
    totals = matrix.sum(axis=0)
    counts = dict.fromkeys(levels,0)
    n = 0
    for subset in combinations(range(len(labels)),k):
        n += 1
        va = matrix[list(subset)].sum(axis=0)
        tr = totals-va
        if min(va.sum(),tr.sum()) < 2:
            continue
        score = min(va.min(),tr.min())
        for m in levels:
            if score >= m:
                counts[m] += 1
    return dict(allocations=n, feasible_counts=counts, groups=labels,
                classes=[str(x) for x in tab.columns], group_class_counts=matrix.tolist())

def model_data(frame,k,m):
    # Form the same constraints anew on every timed call.
    gi, ids = pd.factorize(frame.subject, sort=True)
    ci, classes = pd.factorize(frame.label, sort=True)
    g,c = len(ids),len(classes)
    a = np.bincount(gi*c+ci,minlength=g*c).reshape(g,c).T
    A = np.vstack([np.ones(g,dtype=np.int64),a.sum(axis=0),a])
    lo = np.array([k,2]+[m]*c, dtype=np.int64)
    hi = np.r_[k,len(frame)-2,a.sum(axis=1)-m]
    return [str(v) for v in ids], A,lo,hi

def run_solver(which,df,p,k,m):
    start = time.perf_counter()
    extra = {}
    ids = []
    solve_ms = None
    if which == "SplitShiftLab":
        spec = ssl.ProtocolSpec(target="label",group_col="subject",mode="group",
                test_size=p,min_train_rows=2,min_test_rows=2,min_class_support=m,seed=SEED)
        r = ssl.preflight_group_protocol(df,spec,max_groups=60,max_rows=CAP,
                                        max_class_allocations=BUDGET)
        if r.get("required_validation_groups") != k:
            raise ValueError("Wrong group cardinality or invalid input")
        status = r["status"]
        reason = r["search"]["termination_reason"]
        ids = (r.get("certificate") or {}).get("validation_group_ids",[])
        extra = {key:r["search"][key] for key in ("dp_witness_checks",
                 "enumeration_candidates_examined","physical_batch_candidates")}
    elif which == "HiGHS":
        groups,A,lo,hi = model_data(df,k,m)
        g = len(groups)
        cons = LinearConstraint(A,lo,hi)
        t = time.perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Unrecognized options detected: .*threads.*",category=RuntimeWarning)
            result = milp(np.zeros(g), integrality=np.ones(g),bounds=Bounds(0,1),
                          constraints=cons, options={"threads":1,"time_limit":float(LIMIT)})
        solve_ms = (time.perf_counter()-t)*1000
        reason = str(result.message)
        if result.status in (0,1) and result.x is not None:
            if not np.all(np.isfinite(result.x)) or not np.all(np.minimum(abs(result.x),abs(result.x-1))<=1e-6):
                raise ValueError("Nonbinary witness returned by HiGHS")
            ids = [groups[i] for i,x in enumerate(result.x) if x>.5]
            status = "feasible"
        elif result.status==2:
            status = "infeasible"
        elif result.status==1:
            status = "undetermined"
        else:
            raise RuntimeError(reason)
    else:
        groups,A,lo,hi = model_data(df,k,m)
        model = cp_model.CpModel()
        x = [model.new_bool_var(f"x{i}") for i in range(len(groups))]
        for row,a,b in zip(A,lo,hi):
            expr = sum(int(v)*var for v,var in zip(row,x))
            model.add(expr>=int(a))
            model.add(expr<=int(b))
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = SEED
        solver.parameters.max_time_in_seconds = float(LIMIT)
        t = time.perf_counter()
        raw = solver.solve(model)
        solve_ms = (time.perf_counter()-t)*1000
        reason = solver.status_name(raw)
        if raw in (cp_model.OPTIMAL,cp_model.FEASIBLE):
            status = "feasible"
            ids = [groups[i] for i,var in enumerate(x) if solver.value(var)]
        elif raw==cp_model.INFEASIBLE:
            status = "infeasible"
        elif raw==cp_model.UNKNOWN:
            status = "undetermined"
        else:
            raise RuntimeError(reason)
    elapsed_ms = (time.perf_counter()-start)*1000
    return dict(status=status,reason=reason,groups=ids,pipeline_ms=elapsed_ms,
                solver_api_ms=solve_ms,**extra)

def audit(df,selected,k,m):
    # Recheck returned witnesses on the actual rows outside the timing window.
    all_ids = df.subject.unique()
    mapping = {str(x):x for x in all_ids}
    if len(selected)!=k or len(set(selected))!=k or not set(selected)<=set(mapping):
        return False
    mask = df.subject.isin([mapping[x] for x in selected])
    if min(int(mask.sum()), int((~mask).sum()))<2:
        return False
    labels = df.label.unique()
    for part in (mask,~mask):
        counts = df.loc[part,"label"].value_counts().reindex(labels,fill_value=0)
        if counts.min()<m:
            return False
    return True

def worker(pipe, name, path):
    global np,pd,ssl,LinearConstraint,Bounds,milp,cp_model
    try:
        import numpy as np
        import pandas as pd
        from ortools.sat.python import cp_model
        from scipy.optimize import LinearConstraint,Bounds,milp
        import splitshiftlab as ssl
        df=load_data(name,path)
        pipe.send(("ready",len(df)))
        while True:
            req = pipe.recv()
            if req is None:
                break
            r = run_solver(*req[:1],df,*req[1:])
            pipe.send(("result",r))
            if r["status"]=="feasible":
                ok = audit(df,r["groups"],req[2],req[3])
            else:
                ok = None
            pipe.send(("audit",ok))
    except Exception:
        pipe.send(("failure",traceback.format_exc()))
    finally:
        pipe.close()

class Runner:
    def __init__(self,name,path):
        self.name,self.path = name,path
        self.proc = None
    def receive(self,label,limit):
        if not self.pipe.poll(limit):
            raise TimeoutError(label)
        kind,payload = self.pipe.recv()
        if kind != label:
            raise RuntimeError(str(payload))
        return payload
    def run(self,which,p,k,m):
        if self.proc is None:
            ctx=mp.get_context("spawn")
            self.pipe,child=ctx.Pipe()
            self.proc=ctx.Process(target=worker,args=(child,self.name,self.path))
            self.proc.start()
            child.close()
            self.receive("ready",180)
        self.pipe.send((which,p,k,m))
        try:
            result=self.receive("result",LIMIT)
        except TimeoutError:
            self.close(force=True)
            return dict(status="undetermined",reason="external_wall_timeout",
                        groups=[],witness_valid=None,pipeline_ms=None,solver_api_ms=None)
        result["witness_valid"]=self.receive("audit",120)
        return result
    def close(self,force=False):
        if self.proc is None:
            return
        if self.proc.is_alive() and not force:
            try:
                self.pipe.send(None)
                self.proc.join(3)
            except (OSError,EOFError):
                pass
        if self.proc.is_alive():
            self.proc.terminate()
        self.proc.join()
        self.pipe.close()
        self.proc=None

def csv_file(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k:json.dumps(v) if isinstance(v,list) else v for k,v in r.items()})

def main():
    global np,pd
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--har",type=Path)
    parser.add_argument("--mh",type=Path)
    parser.add_argument("--out",type=Path,default=Path("out"))
    parser.add_argument("--repeats",type=int,default=5)
    args=parser.parse_args()
    if bool(args.har)!=bool(args.mh) or args.repeats<1:
        parser.error("Provide both CSV files or neither. Use at least one repeat.")
    import numpy as np
    import pandas as pd
    import splitshiftlab as ssl
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    root=args.out/(("comparison_" if args.har else "smoke_")+stamp)
    root.mkdir(parents=True)
    print("Run directory:",root,flush=True)
    base=Path(ssl.__file__).parent
    env=dict(platform=platform.platform(),python=sys.version,splitshiftlab=ssl.__version__,
        packages={p:metadata.version(p) for p in ("pandas","numpy","scipy","ortools","protobuf","scikit-learn")},
        package_source_sha256={f.name:digest(f) for f in sorted(base.glob("*.py"))},
        script_sha256=digest(__file__),seed=SEED,workers_requested=1,timeout_s=LIMIT,
        splitshiftlab_max_rows=CAP,splitshiftlab_max_allocations=BUDGET,
        repeats=args.repeats,warmups=1,mode="real" if args.har else "smoke",
        scope="Two-column subject/label workflow from an in-memory table. No feature columns, CSV load, startup, exhaustive reference or external witness audit in pipeline_ms. Includes preflight internal checks or comparator aggregation, modelling and solve. solver_api_ms is only for external engines. Different overheads, not a pure search-speed comparison. Timeouts unresolved. Repeats are not independent datasets.")
    write(root/"environment.json",env)
    shutil.copyfile(__file__,root/"compare_v020.py")
    tasks=[("smoke",None,(30,6,2),.5,3,[2,6],[18,0])]
    if args.har:
        if args.har.resolve()==args.mh.resolve():
            raise ValueError("Two different CSV inputs are required")
        tasks += [("HAR",args.har,(7352,21,6),.25,6,[322,323],[1,0]),
                  ("MHEALTH",args.mh,(1215745,10,13),.30,3,[3174,3175],[8,0])]
    rng=random.Random(SEED)
    rows=[]
    summary=[]
    for name,path,shape,p,k,levels,expected in tasks:
        print("Checking",name,flush=True)
        df=load_data(name,path)
        actual=(len(df),df.subject.nunique(),df.label.nunique())
        if actual!=shape:
            raise ValueError(f"{name} expected {shape}, got {actual}. Check the development CSV.")
        ref=reference(df,k,levels)
        ref.update(rows=len(df),k=k,fraction=p,min_train_rows=2,min_validation_rows=2,
                   csv_sha256=digest(path) if path else None)
        write(root/(name+"_reference.json"),ref)
        if list(ref["feasible_counts"].values())!=expected:
            raise ValueError(f"{name}: reference boundary changed. Inspect the input before proceeding.")
        del df
        runner=Runner(name,path)
        try:
            for m in levels:
                truth = "feasible" if ref["feasible_counts"][m] else "infeasible"
                n=1 if name=="smoke" else args.repeats
                for rep in range(n+1):
                    order=SOLVERS.copy()
                    rng.shuffle(order)
                    for pos,which in enumerate(order,1):
                        rec=dict(dataset=name,G=shape[1],N=shape[0],C=shape[2],k=k,m=m,
                                 reference=truth,solver=which,repeat=rep,warmup=rep==0,position=pos)
                        try:
                            rec.update(runner.run(which,p,k,m))
                        except Exception as exc:
                            rec.update(status="error",reason=str(exc))
                            rows.append(rec)
                            csv_file(root/"runs.csv",rows)
                            raise
                        rec["agrees"]=rec["status"]==truth and (
                            rec["status"]!="feasible" or rec["witness_valid"] is True)
                        rows.append(rec)
                        csv_file(root/"runs.csv",rows)
                        if not rec["agrees"] and (name=="smoke" or rec["status"]!="undetermined"):
                            raise RuntimeError(f"Unexpected result: {rec}. See runs.csv.")
                    if name!="smoke":
                        print(f"{name} m={m} | {'warmup' if rep==0 else f'round {rep}/{n}'}",flush=True)
                for which in SOLVERS:
                    sub=[r for r in rows if r["dataset"]==name and r["m"]==m and
                         r["solver"]==which and not r["warmup"]]
                    times=[r["pipeline_ms"] for r in sub if r["agrees"]]
                    q=np.percentile(times,[25,50,75]) if times else [None]*3
                    item=dict(dataset=name,m=m,solver=which,reference=truth,runs=len(sub),
                              verified_agreement=len(times),unresolved=sum(r["status"]=="undetermined" for r in sub),
                              solved_median_ms=q[1],solved_q25_ms=q[0],solved_q75_ms=q[2])
                    summary.append(item)
                    csv_file(root/"summary.csv",summary)
                    print(f"{name} m={m} {which}: {len(times)}/{len(sub)} match ({truth})",flush=True)
        finally:
            runner.close()
    chosen=[r for r in rows if not r["warmup"] and ((r["dataset"]!="smoke")==bool(args.har))]
    ok=sum(int(r["agrees"]) for r in chosen)
    print(f"Verified matches: {ok}/{len(chosen)} | unresolved: {len(chosen)-ok}")
    print("Results:",root/"summary.csv")
    bundle=shutil.make_archive(str(root),"zip",root)
    print("Evidence ZIP:",bundle)
    if ok!=len(chosen):
        print("Inspect unresolved runs before reporting results.")
        return 2
    return 0

if __name__=="__main__":
    mp.freeze_support()
    raise SystemExit(main())

"""V0.2.0. Local SplitShiftLab preflight scaling, memory and search-budget study.
Run in the V0.2.0 environment: python scale_v020.py --out out/v020
No downloads or private source paths. Embedded group counts reconstruct a metadata
fixture only. No raw HAR CSV is required. Reads no final-test data.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse, csv, hashlib, json, math, platform, random, shutil, subprocess, sys, time
from datetime import datetime, timezone
from itertools import combinations
from fractions import Fraction
from pathlib import Path
from statistics import median
from importlib import metadata
import psutil

# UCI HAR official training partition, Reyes-Ortiz et al., DOI 10.24432/C54S4K.
# Aggregate counts from the supplied Step 21 HAR_reference.json (rows grouped anew).
HAR = {'allocations': 54264, 'feasible_counts': {'322': 1, '323': 0}, 'groups': ['subject_01', 'subject_03', 'subject_05', 'subject_06', 'subject_07', 'subject_08', 'subject_11', 'subject_14', 'subject_15', 'subject_16', 'subject_17', 'subject_19', 'subject_21', 'subject_22', 'subject_23', 'subject_25', 'subject_26', 'subject_27', 'subject_28', 'subject_29', 'subject_30'], 'classes': ['1', '2', '3', '4', '5', '6'], 'group_class_counts': [[95, 53, 49, 47, 53, 50], [58, 59, 49, 52, 61, 62], [56, 47, 47, 44, 56, 52], [57, 51, 48, 55, 57, 57], [57, 51, 47, 48, 53, 52], [48, 41, 38, 46, 54, 54], [59, 54, 46, 53, 47, 57], [59, 54, 45, 54, 60, 51], [54, 48, 42, 59, 53, 72], [51, 51, 47, 69, 78, 70], [61, 48, 46, 64, 78, 71], [52, 40, 39, 73, 73, 83], [52, 47, 45, 85, 89, 90], [46, 42, 36, 62, 63, 72], [59, 51, 54, 68, 68, 72], [74, 65, 58, 65, 74, 73], [59, 55, 50, 78, 74, 76], [57, 51, 44, 70, 80, 74], [54, 51, 46, 72, 79, 80], [53, 49, 48, 60, 65, 69], [65, 65, 62, 62, 59, 70]], 'rows': 7352, 'k': 6, 'fraction': 0.25, 'min_train_rows': 2, 'min_validation_rows': 2, 'csv_sha256': 'e2daefd4dad8823dbb4b2a5e112a4279b1f56eab61cf423921460fc08f2cdbcb'}
SEED=20261207
B=250000
SLIMIT=30
MIB=1024**2

def hashfile(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def plan():
    # Ordered reference search independent of the preflight solver.
    A=HAR["group_class_counts"]
    totals=list(map(sum,zip(*A)))
    first=None
    peak=-1
    for pos,idx in enumerate(combinations(range(len(A)),6),1):
        v=[sum(A[j][col] for j in idx) for col in range(len(totals))]
        score=min(v+[a-b for a,b in zip(totals,v)])
        peak=max(peak,score)
        if score>=322 and first is None:
            first=pos
    if (peak,first,pos)!=(322,3845,54264):
        raise ValueError("Unexpected HAR reference counts")
    cases=[]
    def add(fam,g,n,p,m,b,truth,expect):
        cases.append(dict(family=fam,G=g,N=n,p=p,k=math.ceil(g*Fraction(str(p))),
                          m=m,budget=b,truth=truth,expected=expect))
    for g in (10,15,20,25,30,40,50,60):
        for p in (.25,.5):
            # Two rare rows occur in one indivisible group. Enough globally,
            # impossible to supply both partitions. Balanced groups of 100 rows.
            add("group_stress",g,g*100,p,1,B,"infeasible",
                "infeasible")
    for n in (1000,5000,10000,50000,100000,200000,200020):
        add("rows",20,n,.25,1,B,"feasible","feasible" if n<=200000 else "undetermined")
    add("group_cap",61,6100,.25,1,B,"feasible","undetermined")
    for m in (322,323):
        for b in (1,2,10,100,1000,first-1,first,10000,pos-1,pos,B):
            truth="feasible" if m==322 else "infeasible"
            add("HAR_counts",21,7352,.25,m,b,truth,truth if b>=(first if m==322 else pos) else "undetermined")
    random.Random(SEED).shuffle(cases)
    return cases

def frame(c):
    import pandas as pd
    import numpy as np
    if c["family"]=="HAR_counts":
        pairs=[(u,int(y)) for u in HAR["groups"] for y in HAR["classes"]]
        row=np.repeat(np.arange(len(pairs)),np.array(HAR["group_class_counts"]).ravel())
        return pd.DataFrame({"subject":np.asarray([u for u,y in pairs],object)[row],
                             "label":np.asarray([y for u,y in pairs])[row]})
    n,g=c["N"],c["G"]
    ids=np.repeat(np.array([f"S{i:02d}" for i in range(g)],object),n//g)
    y=np.arange(n)%2
    if c["family"]=="group_stress":
        y[:]=0
        y[:2]=1
    return pd.DataFrame({"subject":ids,"label":y})

def hwm():
    proc=psutil.Process()
    if os.name=="nt":
        return proc.memory_info().peak_wset/MIB
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(MIB if sys.platform=="darwin" else 1024)

def worker(case,reps):
    import gc
    from splitshiftlab import ProtocolSpec,preflight_group_protocol
    df=frame(case)
    spec=ProtocolSpec(target="label",group_col="subject",test_size=case["p"],
                      min_class_support=case["m"],min_train_rows=2,min_test_rows=2,seed=SEED)
    if len(df)!=case['N'] or df.subject.nunique()!=case["G"]:
        raise RuntimeError("Input shape mismatch")
    gc.collect()
    base=psutil.Process().memory_info().rss/MIB
    prepeak=hwm()
    print("READY",flush=True)
    last=None
    for i in range(reps+1):
        gc.collect()
        t=time.perf_counter_ns()
        r=preflight_group_protocol(df,spec,max_class_allocations=case["budget"],
                                   max_groups=60,max_rows=200000)
        ms=(time.perf_counter_ns()-t)/1e6
        mem=hwm()
        s=r["search"]
        verdict=r["status"]
        ids=(r.get('certificate') or {}).get('validation_group_ids',[])
        d=dict(repeat=i,warmup=i==0,verdict=verdict,reason=s["termination_reason"],
               elapsed_ms=round(ms,6),baseline_rss_mib=round(base,3),preflight_start_hwm_mib=round(prepeak,3),
               process_peak_mib=round(mem,3),logical=s["enumeration_candidates_examined"],
               physical=s["physical_batch_candidates"],dp_checks=s["dp_witness_checks"],
               k_actual=r.get("required_validation_groups"),witness_ids=ids)
        if i==0:last=(verdict,ids)
        d["check"]=(verdict==case["expected"] and last==(verdict,ids)
                    and d["k_actual"]==case["k"] and d["physical"]<=case["budget"]
                    and (bool(ids)==(verdict=="feasible")))
        if case["family"]=="group_stress":
            d["check"] = (d["check"] and d["reason"]=="INSUFFICIENT_CLASS_GROUPS"
                          and r["evidence_type"]=="necessary_condition"
                          and d["logical"]==d["physical"]==d["dp_checks"]==0)
        print(json.dumps(d),flush=True)
    # Audit the identical repeated witness once after all timings and HWM readings.
    valid=None
    if ids:
        mask=df.subject.isin(ids)
        valid=(len(set(ids))==len(ids)==case["k"] and df.loc[mask,"subject"].nunique()==case["k"]
               and min(int(mask.sum()),int((~mask).sum()))>=2)
        for side in (mask,~mask):
            if df.loc[side,"label"].value_counts().reindex(df.label.unique(),fill_value=0).min()<case["m"]:
                valid=False
    print(json.dumps(dict(witness_valid=valid)),flush=True)

def measure(c,reps):
    # Separate worker per configuration, one live worker at a time.
    import queue,threading
    proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"--child",json.dumps(c),
                           "--repeats",str(reps)],stdout=subprocess.PIPE,text=True)
    q=queue.Queue()
    def drain():
        for line in proc.stdout:
            q.put(line.strip())
        q.put(None)
    threading.Thread(target=drain,daemon=True).start()
    def receive(seconds):
        try:
            line=q.get(timeout=seconds)
        except queue.Empty:
            raise TimeoutError("worker deadline exceeded")
        if line is None:raise RuntimeError("worker exited unexpectedly, see terminal")
        return line
    try:
        if receive(120)!="READY":raise RuntimeError("unexpected worker output")
        result=[json.loads(receive(SLIMIT)) for _ in range(reps+1)]
        aud=json.loads(receive(90))
        if proc.wait(timeout=20)!=0:raise RuntimeError("worker failed")
        for d in result:
            d.update(aud)
            d["check"]=bool(d["check"] and aud["witness_valid"] is not False)
        return result
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()

def emit(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as h:
        cols=list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(h,fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v) if isinstance(v,list) else v for k,v in row.items()})

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--child",help=argparse.SUPPRESS)
    ap.add_argument("--out",type=Path,default=Path("out/v020"))
    ap.add_argument("--repeats",type=int,default=5)
    ap.add_argument("--quick",action="store_true",help="Small installation check")
    args=ap.parse_args()
    if args.repeats<1:raise ValueError("Use at least one repeat")
    if args.child:
        worker(json.loads(args.child),args.repeats)
        return 0
    import splitshiftlab as ssl
    import numpy as np
    if ssl.__version__ != "0.2.0":
        raise SystemExit("Use the Python environment containing SplitShiftLab 0.2.0.")
    cases=plan()
    if args.quick:
        cases=[c for c in cases if (c["family"]=="HAR_counts" and c["m"]==322 and c["budget"] in (3844,3845))
               or (c["family"]=="rows" and c["N"]==1000)
               or (c["family"]=="group_stress" and c["G"]==10 and c["p"]==.5)]
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    root=args.out/(("quick_" if args.quick else "scaling_")+stamp)
    root.mkdir(parents=True)
    shutil.copyfile(__file__,root/"scale_v020.py")
    env=dict(version=ssl.__version__,os=platform.platform(),python=platform.python_version(),
             packages={k:metadata.version(k) for k in ("pandas","numpy","psutil")},
             script_sha256=hashfile(__file__),package_source_sha256={p.name:hashfile(p) for p in Path(ssl.__file__).parent.glob("*.py")},
             cpu_logical=psutil.cpu_count(),ram_gib=round(psutil.virtual_memory().total/1024**3,2),
             repeats=args.repeats,warmups=1,seed=SEED,deadline_s=SLIMIT,
             scope="One fresh child per configuration. One warmup then measured preflight calls. Time excludes imports, frame construction and external witness check. Worker deadline covers the interval between results, including GC and IPC. Timeout is a measurement failure. Process peak is cumulative resident high-water mark including Python, imports, input preparation and warmup, up to last preflight. No subtraction of baseline. Only SplitShiftLab tested.",
             data="group_stress: equal-sized groups of 100, all rare rows in group 0. rows: 20 equal groups, both labels. group_cap: 61 groups. HAR_counts: metadata reconstructed from UCI HAR train group-class counts, CSV order and feature columns excluded.",
             caps=dict(groups=60,rows=200000),quick=args.quick)
    (root/"environment.json").write_text(json.dumps(env,indent=2),encoding="utf-8")
    records=[]; summary=[]
    print(f"Starting {len(cases)} configurations. Folder: {root}",flush=True)
    for i,c in enumerate(cases,1):
        print(f"[{i}/{len(cases)}] {c['family']} G={c['G']} N={c['N']} k={c['k']} m={c['m']} B={c['budget']}",flush=True)
        s=dict(id=i,**c,combinations=math.comb(c["G"],c["k"]))
        try:
            results=measure(c,args.repeats)
            records.extend([dict(**s,**d) for d in results])
            good=all(d["check"] for d in results)
            q1,med,q3=np.percentile([d["elapsed_ms"] for d in results[1:]],[25,50,75])
            last=results[-1]
            s.update(check=good,verdict=last["verdict"],reason=last["reason"],median_ms=med,
                     q1_ms=q1,q3_ms=q3,iqr_ms=q3-q1,process_peak_mib=last["process_peak_mib"],
                     logical=last["logical"],physical=last["physical"])
        except Exception as exc:
            s.update(check=False,verdict="measurement_failure",reason=str(exc))
            print("Stopped:",exc,flush=True)
        summary.append(s)
        emit(root/"summary.csv",summary)
        if records:emit(root/"runs.csv",records)
        if not s["check"]:break
    good=sum(s["check"] for s in summary)
    print(f"Verified configurations: {good}/{len(cases)}")
    print("Measured calls:",sum(not r['warmup'] for r in records))
    print("Evidence ZIP:",shutil.make_archive(str(root),"zip",root))
    return 0 if good==len(cases) else 2

if __name__=="__main__":
    raise SystemExit(main())

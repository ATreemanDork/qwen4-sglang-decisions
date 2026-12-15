import glob, json, math, os, statistics as st, os
R="results"; B=os.environ.get("JEV_BENCH","./jev-decision-bench")+"/artifacts"
T=("hatecheck-noul","trec-score","banking77-choice")
S4=("cold","hit","bmiss","bhit")
def sd(v): return st.stdev(v)
def summ(sds,cvs,label):
    rms=math.sqrt(st.mean(x*x for x in sds))
    print(f"   {label:34s} mean SD {100*st.mean(sds):5.2f} pts | RMS SD {100*rms:5.2f} pts | median SD {100*st.median(sds):5.2f} pts | mean CV {100*st.mean(cvs):5.2f}%")
for mode,port,name in (("raw",9255,"Qwen4 rc5 (9255)"),("typed",9250,"Qwen3.8 (9250)")):
    print(f"\n=== {name}: per-item spread across the 4 states (cold, hit, batched-miss, batched-hit)")
    for t in T:
        rows=[json.loads(l) for l in open(f"{R}/fs_{mode}_{port}_{t}.jsonl")]
        own=[];fix=[];gold=[];accs={s:0 for s in S4}
        for r in rows:
            c=r["cold"]["p"]; w=max(range(len(c)),key=c.__getitem__)
            top=[max(r[s]["p"]) for s in S4]
            own.append(top); fix.append([r[s]["p"][w] for s in S4]); gold.append([r[s]["p"][r["gold"]] for s in S4])
            for s in S4: accs[s]+= max(range(len(r[s]["p"])),key=r[s]["p"].__getitem__)==r["gold"]
        n=len(rows)
        print(f" {t} (n={n})")
        for lab,M in (("winner's own prob",own),("cold-winner's prob (fixed label)",fix),("gold-label prob",gold)):
            sds=[sd(v) for v in M]; cvs=[sd(v)/max(st.mean(v),1e-9) for v in M]
            summ(sds,cvs,lab)
        al=[accs[s]/n for s in S4]
        print(f"   accuracy across the 4 states: {[round(100*a,2) for a in al]}  SD {100*sd(al):.2f} pts")

# Optional: needs your own two JEV runs under $JEV_BENCH/artifacts/runs (aggregates only are published from this).
if os.path.isdir(B+"/runs"):
    print("\n=== JEV: per-item spread across its 2 runs (selected probability; 2 values so SD = |diff|/sqrt2)")
    for t in T:
        ds=sorted(glob.glob(f"{B}/runs/{t}-v0--typesafe--jev-latest--*"))
        P=[]
        for d in ds:
            P.append({json.loads(l)["decision_id"]:json.loads(l) for l in open(d+"/predictions.jsonl")})
        ids=sorted(set(P[0])&set(P[1]))
        v=[[P[0][i]["selected_probability"] or 0,P[1][i]["selected_probability"] or 0] for i in ids]
        sds=[sd(x) for x in v]; cvs=[sd(x)/max(st.mean(x),1e-9) for x in v]
        print(f" {t} (n={len(ids)})"); summ(sds,cvs,"selected prob")

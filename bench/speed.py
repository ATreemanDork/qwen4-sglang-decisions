import json, os, time, random, statistics as st, urllib.request, threading, concurrent.futures as cf, sys
B="http://%s:%s"%(os.environ.get("SGLANG_HOST","127.0.0.1"),os.environ.get("SGLANG_PORT","9255")); M=os.environ.get("SGLANG_MODEL","Qwen3")
W=[l.strip() for l in open("/usr/share/dict/words")] if __import__("os").path.exists("/usr/share/dict/words") else [f"w{i}x" for i in range(5000)]
def stream(prompt,max_tokens,ignore_eos=True):
    body={"model":M,"messages":[{"role":"user","content":prompt}],"max_tokens":max_tokens,"temperature":0,
          "stream":True,"stream_options":{"include_usage":True},"ignore_eos":ignore_eos,
          "chat_template_kwargs":{"enable_thinking":False}}
    r=urllib.request.Request(B+"/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    t0=time.perf_counter(); first=None; last=None; usage=None; n=0
    with urllib.request.urlopen(r,timeout=900) as f:
        for raw in f:
            l=raw.decode().strip()
            if not l.startswith("data:") or l.endswith("[DONE]"): continue
            d=json.loads(l[5:])
            if d.get("usage"): usage=d["usage"]
            ch=d.get("choices") or []
            if ch and ch[0]["delta"].get("content"):
                now=time.perf_counter()
                if first is None: first=now
                last=now
    return {"ttft":first-t0,"decode_s":(last-first) if last and first else None,"total":time.perf_counter()-t0,
            "pt":usage["prompt_tokens"],"ct":usage["completion_tokens"],"cached":(usage.get("prompt_tokens_details") or {}).get("cached_tokens")}
def uniq(nwords): return " ".join(random.choices(W,k=nwords))
def info():
    return json.load(urllib.request.urlopen(B+"/get_server_info"))["internal_states"][0]
out={}
stream("Say hi.",16)  # warm
print("prefill (unique prompts, max_tokens=1, concurrency 1)")
out["prefill"]=[]
for nw in (500,2000,8000,20000):
    rs=[stream("Summarize: "+uniq(nw),1,False) for _ in range(3)]
    pt=st.mean(r["pt"] for r in rs); tt=st.median(r["ttft"] for r in rs)
    out["prefill"].append({"prompt_tokens":pt,"ttft_s":tt,"tok_per_s":pt/tt,"cached":[r["cached"] for r in rs]})
    print(f"  {pt:8.0f} tok  TTFT {tt:6.3f}s  {pt/tt:8.0f} prefill tok/s")
print("decode (short unique prompt, 512 new tokens, ignore_eos)")
out["decode"]=[]
for c in (1,2,4,8,16):
    n=c*3; t0=time.perf_counter()
    with cf.ThreadPoolExecutor(c) as ex: rs=list(ex.map(lambda i: stream(f"Write a long detailed essay about {uniq(3)}. Keep going without stopping.",512),range(n)))
    wall=time.perf_counter()-t0
    per=[r["ct"]/r["decode_s"] for r in rs if r["decode_s"]]
    agg=sum(r["ct"] for r in rs)/wall
    row={"concurrency":c,"requests":n,"per_stream_tok_s_median":st.median(per),"per_stream_sd":st.stdev(per) if len(per)>1 else 0,
         "aggregate_tok_s":agg,"ttft_p50":st.median(r["ttft"] for r in rs),"ttft_max":max(r["ttft"] for r in rs),"spec_accept_len":info().get("avg_spec_accept_length")}
    out["decode"].append(row)
    print(f"  c={c:2d} n={n:2d} per-stream {row['per_stream_tok_s_median']:6.1f} tok/s (SD {row['per_stream_sd']:.1f}) | aggregate {agg:7.1f} tok/s | TTFT p50 {row['ttft_p50']:.3f}s max {row['ttft_max']:.3f}s | accept_len {row['spec_accept_len']}")
json.dump(out,open(os.path.join(os.environ.get("RESULTS_DIR","results"),"speed_9255.json"),"w"),indent=1)  # RESULTS_DIR: do not overwrite the shipped file

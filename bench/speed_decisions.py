import concurrent.futures as cf, glob, json, os, random, sys, time, statistics as st, urllib.request, urllib.error
sys.path.insert(0,os.environ.get('JEV_BENCH', './jev-decision-bench')+'/src')
from jev_decision_bench.adapters import build_adapter
PORT=9255; BASE=f'http://{os.environ.get('SGLANG_HOST', '127.0.0.1')}:{PORT}'
MODEL=json.load(urllib.request.urlopen(BASE+'/v1/models',timeout=30))['data'][0]['id']
cfg=json.load(open('bench/local-sglang.json')); cfg['endpoint']=BASE+'/v1/systemone'; cfg['model_id']=MODEL
os.environ['LOCAL_SGLANG_KEY']='unused'; ad=build_adapter(cfg); random.seed(11)
def flush():
    for _ in range(100):
        try: urllib.request.urlopen(urllib.request.Request(BASE+'/flush_cache',data=b'',method='POST'),timeout=60); return
        except urllib.error.HTTPError as e:
            if e.code!=400: raise
            time.sleep(0.2)
    raise RuntimeError('flush refused')
def call(b):
    t=time.perf_counter(); r=urllib.request.Request(BASE+'/v1/systemone',data=json.dumps(b).encode(),headers={'Content-Type':'application/json'})
    json.load(urllib.request.urlopen(r,timeout=300)); return time.perf_counter()-t
def pct(v,p): v=sorted(v); return v[min(len(v)-1,int(round(p/100*(len(v)-1))))]
out={}
for task,fn in (('hatecheck-noul','records.noul.jsonl'),('banking77-choice','records.choice.jsonl'),('trec-score','records.score.jsonl')):
    f=glob.glob(fos.environ.get('JEV_BENCH', './jev-decision-bench')+'/artifacts/experiments/{task}/v0/*/{fn}')[0]
    plen=[len(json.loads(l)['prompt_ids']) for l in open(f'bench/out3/ids_{task}.jsonl')]
    recs=random.sample([json.loads(l) for l in open(f)],128); bodies=[ad.render(r) for r in recs]
    call(bodies[0])  # warm kernels
    out[task]={'prompt_tokens_median':st.median(plen),'prompt_tokens_p95':pct(plen,95)}
    print(f'{task}: prompt tokens median {st.median(plen):.0f}, p95 {pct(plen,95):.0f}')
    for c in (1,4,8,16):
        flush(); t0=time.perf_counter()
        if c==1: lat=[call(b) for b in bodies[:64]]; n=64
        else:
            with cf.ThreadPoolExecutor(c) as ex: lat=list(ex.map(call,bodies)); n=128
        wall=time.perf_counter()-t0
        row={'c':c,'n':n,'p50_ms':1000*pct(lat,50),'p95_ms':1000*pct(lat,95),'max_ms':1000*max(lat),'decisions_per_s':n/wall}
        out[task][f'c{c}']=row
        print(f"  c={c:2d} n={n:3d} p50 {row['p50_ms']:7.0f} ms  p95 {row['p95_ms']:7.0f} ms  max {row['max_ms']:7.0f} ms  {row['decisions_per_s']:6.2f} decisions/s")
json.dump(out,open(os.path.join(os.environ.get('RESULTS_DIR','results'),'speed_decisions_9255.json'),'w'),indent=1)  # RESULTS_DIR: do not overwrite the shipped file

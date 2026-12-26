"""Recompute descriptive diagnostics. Usage: python risk.py PATH_TO_R4_DATA"""
import sys, csv, json, gzip
from pathlib import Path
from collections import defaultdict
from statistics import mean
from random import Random
from math import floor
def pct(a,p):
    z=p*(len(a)-1)
    i=floor(z)
    return a[i]+(a[i+1]-a[i])*(z-i)
root=Path(sys.argv[1])
out=Path(__file__).resolve().parent
names={'LunarLander-v3':'LunarLander','MiniGrid-Dynamic-Obstacles-5x5-v0':'MG-DynObs','Tactical-Pursuit-Evasion-v2':'Tac-Pursuit'}
rows=[]
for b in (25,50,100):
    key=f'E5_{b}ms'
    data=defaultdict(list)
    with gzip.open(root/(key+'_intervals.jsonl.gz')) as f:
        for x in map(json.loads,f):
            if x['method']=='RB-DLGPR-ACI':
                data[x['run_id']].append(x)
    sums={x['run_id']:x for x in map(json.loads,open(root/(key+'_summary.jsonl'))) if x['arm']=='RB-DLGPR-ACI'}
    assert len(data)==60 and data.keys()==sums.keys()
    for e,label in names.items():
        vals=[]; flags=0; fb=0; hits=0; seeds=set()
        for k in sorted(data):
            if sums[k]['env_id']!=e:continue
            t=sorted(data[k],key=lambda x:x['interval_idx'])
            seeds.add(sums[k]['seed'])
            assert [x['interval_idx'] for x in t]==list(range(1,101))
            last=0
            for x in t:
                assert x['budget_loop_ms']==b and x['env_id']==e
                assert (x['used_ms']>b)==bool(x['overrun_flag'])
                assert x['publish_ns']<=x['deadline_ns']
                cnt=x['decisions_with_iqr_fallback']
                assert cnt>=last
                flags+=cnt>last
                last=cnt
            assert last==sums[k]['decisions_with_iqr_fallback']
            fb+=last
            n=sum(x['overrun_flag'] for x in t)
            assert n==sums[k]['overruns_count']
            hits+=n
            vals.append(n)
        assert seeds==set(range(2000,2020)) and len(vals)==20
        rng=Random(20261226)
        boot=sorted(sum(rng.choices(vals,k=20))/20 for _ in range(20000))
        rows.append([label,b,hits,mean(vals),pct(boot,.025),pct(boot,.975),mean(vals)-5,flags,flags/20,fb])
with open(out/'risk.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['task','ms','overruns_of_2000','rate_pct','pointwise_low_pct','pointwise_high_pct','delta_pp','intervals_with_fallback','intervals_with_fallback_pct','fallback_decisions'])
    for r in rows:w.writerow([round(x,5) if isinstance(x,float) else x for x in r])
with open(out.parent/'manuscript/tables/r5_risk_rows.tex','w') as f:
    for i,(label,b,n,r,lo,hi,d,flags,p,fb) in enumerate(rows):
        if i in (3,6):print(r'\midrule',file=f)
        print(f'{label} & {b} & {n} & {r:.2f} & [{lo:.2f}, {hi:.2f}] & ${d:+.2f}$ & {p:.2f} '+r'\\',file=f)

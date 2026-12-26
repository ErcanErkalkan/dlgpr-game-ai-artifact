"""Usage: python compare_ppo_a2c.py PATH_TO_EXTRACTED_R4_REPRODUCIBILITY_ROOT"""
import json, sys, csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
root=Path(sys.argv[1])
fams=json.loads((root/'analysis/r4_statistics.json').read_text(encoding='utf8'))['families']
rows=[]
for b,f in [('E1','E1_AUC_Holm108'),('E1_TIGHT','E1_TIGHT_AUC_Holm36'),('E5_50ms','E5_50ms_AUC_Holm9')]:
    runs=defaultdict(dict)
    for x in map(json.loads,open(root/'data'/(b+'_summary.jsonl'),encoding='utf8')):
        idx=(x['env_id'],x.get('arm',x.get('method')))
        assert x['pair_id'] not in runs[idx]
        runs[idx][x['pair_id']]=x
    for pair,c in fams[f]['contrasts'].items():
        env,contrast=pair.split(' | ')
        left,right=contrast.split(' - ')
        if right not in ('PPO-Matched','RL-A2C-Only','PPO-WallClock-ACI'):continue
        if left=='RB/ACI':left='RB-DLGPR-ACI'
        a,z=runs[env,left],runs[env,right]
        assert a.keys()==z.keys() and len(a)==c['n']
        diffs=[a[p]['anytime_auc']-z[p]['anytime_auc'] for p in a]
        assert abs(mean(diffs)-c['mean_diff'])<1.1e-6
        row=[b,env,left,right,f,c['n'],c['win_count'],c['tie_count'],c['loss_count']]
        row += [round(c[k],9) for k in ('mean_diff','boot_ci95_lo_pointwise','boot_ci95_hi_pointwise','holm_p')]
        row += [c['outcome_dir'],round(mean(v['total_rollouts'] for v in a.values()),3),round(mean(v['total_rollouts'] for v in z.values()),3)]
        rows.append(row)
assert len(rows)==27
with open(Path(__file__).with_name('PPO_A2C_27.csv'),'w',encoding='utf8',newline='') as file:
    w=csv.writer(file)
    w.writerow('block task candidate comparator family n wins ties losses mean_AUC_diff pointwise95_lo pointwise95_hi holm_p outcome candidate_mean_rollouts comparator_mean_rollouts'.split())
    w.writerows(rows)

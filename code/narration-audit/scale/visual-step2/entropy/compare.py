import csv,json,math
from pathlib import Path
beta=json.load(open('beta.json'))
text=json.load(open('text_eval.json'))
video=list(csv.DictReader(open('video_scale.csv')))
cols=['eval','beta','top64_H_nats','relative_H','mean_top1','effective_slots','positive_mass']
bt=(beta['34']['beta']+beta['35']['beta'])/2
rows=[]
for k,v in text.items():
 h=v['mem_topk_entropy']
 rows.append([k,bt,h,h/math.log(64),v['mem_top1_weight'],v['mem_effective_slots'],v['mem_pos_weight_mass']])
for r in video:
 h=float(r['top64_H'])
 rows.append(['Ego4D x'+r['mult'],r['beta'],h,h/math.log(64),r['top1'],r['effective'],r['sparse_gold']])
with open('attention.csv','w') as f:
 w=csv.writer(f);w.writerow(cols);w.writerows(rows)
print('done')

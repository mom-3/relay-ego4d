import csv,collections,json
s=json.load(open('key.json'));ratings=open('ratings').read().splitlines()
assert len(s)==len(ratings)==40
cnt=collections.Counter()
for r,v in zip(s,ratings):
 a,why=v.split(' ',1);g,p=a if r['a_gold'] else a[::-1]
 r.update(gold_rating=g,pred_rating=p,notes=why)
 cnt[g+p]+=1
 print(r['n'],g+p,r['text'][18:],r['delta'],'same' if r['pred']==r['full'] else 'other')
 if p!='N':print('  history:',r['history'])
print(cnt)
with open('/mnt/data/relay-blind-review.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(s[0]));w.writeheader();w.writerows(s)
c={
5:'Both hold a box. Nearby narrations describe different sequences involving the box. The original more directly matches standing after pickup.',
10:'Both touch garments. The original aligns better with phone scrolling. The prediction involves a hanger after a photo.',
12:'The prediction shows removing a bulb from a packet. Opening a previously sealed packet is unconfirmed.',
26:'The prediction shows handle contact at a different door. Narrated history favors the original washroom visit.',
35:'The prediction shows bag handling. Nearby narration says putting the bag down and arranging items. Direction of transfer is uncertain.',
39:'Two annotators independently describe wiping hands at both times. Both include towel pickup. Strongest candidate for a second positive.'}
for x in s:
 x['evidence_after_unblinding']=c.get(x['n'],'')
 x['supports_both_visually']=int(x['n'] in [5,10])
 x['repeated_action_with_context_review']=int(x['n'] in [5,10,39])
 x['full_caption_still_same_prediction']=int(x['pred']==x['full'])
with open('/mnt/data/relay-blind-review.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(s[0]));w.writeheader();w.writerows(s)

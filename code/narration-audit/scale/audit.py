import json,collections
rows=json.load(open('manifest.json'))
seen={r['parent'] for r in rows}
held=set(json.load(open('heldout.json')))
assert all((r['parent'] in held)==(r['split']=='val') for r in rows)
assert len(rows)==len({(r['parent'],r['time'],r['text'].lower()) for r in rows})
assert all(r['text'] not in r['history'] for r in rows)
print('history',collections.Counter(len(r['history']) for r in rows))
for file in ('../../eval2048-20261211/roster.jsonl','../../stage2_2b_cot_wave1_1b_passed_cleaned.jsonl'):
 s={json.loads(l)['video_uid'] for l in open(file)}
 print(file,len(s),len(seen&s),len(held&s))
print('max text',max(len(r['text']) for r in rows))

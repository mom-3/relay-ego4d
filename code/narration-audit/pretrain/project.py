import json,sys
rows=[json.loads(line) for line in open(sys.argv[1]) if line.startswith('{"size"')]
f=next(r for r in rows if 'extract_s' in r)
io=rows[-1]
n=84352
chunks=233568
size=160 if f['size']=='256x160' else 448
gb=(chunks*size+n*f['tokens']/1024)*4096/1e9
print('GB',gb,'extract min',f['extract_s'][-1]*chunks/64/60)
for row in rows:
 if row.get('mode')=='ram' and row['C']==64:
  k=row['K'];steps={1:84352,8:13133,16:8291,32:6161}[k]
  print(k,steps,round(row['ms'],3),'ms, epoch s',round(steps*row['ms']/1000,1),'100k steps min',round(row['ms']*100/60,1))

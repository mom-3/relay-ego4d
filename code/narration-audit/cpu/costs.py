import csv,json
with open('costs.csv','w') as f:
 w=csv.writer(f);w.writerow(['clips','input_tokens_each','output_tokens_each','openrouter_usd','h200_clips_per_s_scenario','additional_billed_minutes','gpu_only_usd','faster_than_break_even_clips_s'])
 for n in [1000,10000,json.load(open('work/summary.json'))['candidate']['chunks']]:
  for nt in [1096,1992]:
   orcost=(nt*.25+64*.75)*n/1e6
   for speed in [1,2,5,10]:
    for wait in [0,10]:
     gpu=2.086*(n/speed/3600+wait/60)
     rem=orcost*3600/2.086-wait*60
     w.writerow([n,nt,64,round(orcost,4),speed,wait,round(gpu,4),round(n/rem,4) if rem>0 else 'unreachable'])

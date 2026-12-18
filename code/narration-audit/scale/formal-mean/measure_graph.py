import statistics as st
from pathlib import Path
rows=[list(map(float,l.split()[2:])) for l in Path('results/dmon_fixed.log').read_text().splitlines() if l.startswith('GPU ') and 'N/A' not in l]
print(len(rows))
for k,x in zip(['gr_engine_active','sm_active','sm_occupancy','tensor_active','dram_active'],zip(*rows)):
    print(k,round(st.mean(x),4),round(st.median(x),4))

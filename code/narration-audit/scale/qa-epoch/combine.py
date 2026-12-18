from pathlib import Path
s=Path('cache.py').read_text()
s=s.replace('arm=int(sys.argv[1])',"sizes=json.load(open('qa.json'))['sizes']").replace("N=json.load(open('qa.json'))['sizes'][arm]","prefix=json.load(open('prefix.json'))")
s=s.replace('def decode(i):','def decode(pair):\n    arm,i=pair\n    N=sizes[arm]').replace("p=Path('src')/str(i)","p=Path('src' if arm else 'src0')/str(i)")
a=s.index('    first=next(')
b=s.index('    model=AutoModel',a)
s=s[:a]+"""    todo=[(a,i) for i in range((max(sizes)+511)//512) for a in (0,1)
            if prefix[a]<=i<(sizes[a]+511)//512 and not Path(f'cache/{a}-{i}.pt').exists()]
    if not todo:return
    print('remaining',len(todo),todo[:6])
    fut=pool.submit(decode,todo[0])
"""+s[b:]
s=s.replace('    for i in range(first,1+(N-1)//512):','    for j,(arm,i) in enumerate(todo):').replace('if (i+1)*512<N:fut=pool.submit(decode,i+1)','if j+1<len(todo):fut=pool.submit(decode,todo[j+1])').replace('if i==first:', 'if j==0:').replace("print('cache',i,", "print('cache',arm,i,")
s=s.replace('    print(\'done\',time.time())',"""    assert all(Path(f'cache/{a}-{i}.pt').is_file() for a,N in enumerate(sizes) for i in range((N+511)//512))
    print('done',time.time())""")
Path('writer_both.py').write_text(s)

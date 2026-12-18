from pathlib import Path
import shutil,zipfile,hashlib
out=Path('/mnt/data')
pack=out/'ego4d-pooling.zip'
with zipfile.ZipFile(pack,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for run in ['visual-v3-q112','visual-v3-mean']:
        d=Path('..')/run
        for pat in ['*.py','video_memory/*.py','results/*','REPORT.md','setup.sh','run.sh','banks.sha256','weights.sha256','manifest.json']:
            for f in d.glob(pat):
                if f.is_file():z.write(f,str(f.relative_to('..')))
        for name in ['best.pt','results/comparison.png','REPORT.md','results/curve.csv']:
            dest=out/(run+'-'+Path(name).name)
            shutil.copyfile(d/name,dest)
            if name=='best.pt':
                assert hashlib.sha256(dest.read_bytes()).hexdigest()==(d/'weights.sha256').read_text().split()[0]
    for run in ['visual-v3-step2','visual-step2']:
        for name in ['results/metrics.jsonl','results/details.jsonl','manifest.json']:
            z.write(Path('..')/run/name,run+'/'+name)
with zipfile.ZipFile(pack) as z:
    assert z.testzip() is None
    print(len(z.namelist()),'files OK')

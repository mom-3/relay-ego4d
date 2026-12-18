from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
with ZipFile('/mnt/data/relay-astra-audit.zip','w',compression=ZIP_DEFLATED) as f:
 for folder,patterns in [
 ('astra-audit','*.py run.sh *.md pair.log calibrated.log chronology.log mathcheck.log timeslots.log secondpass.log writer_pairs.log'),
 ('writercheck','NOTES.md probe.py timeprobe.py extra.py eval_scores.py calibrated.py eval.log calibrated.log fullpairs.log cleanup.log'),
 ('priorcheck','*.py *.txt'),
 ('diagnose','NOTES.md analyze.py analysis.log within.py within.log blind/README.md')]:
  for pat in patterns.split():
   for path in Path(folder).glob(pat):f.write(path)
 print(len(f.namelist()),f.testzip())

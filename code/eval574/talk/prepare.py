from pathlib import Path as P
import sys,subprocess as sp
job,p,bill=sys.argv[1:];b='gs://relay-presentation-'+p+'-1215';name='relay-talk-'+job+'-1215'
d=P(job);d.mkdir(exist_ok=True)
(d/'config').write_text(f'export CLOUDSDK_CORE_PROJECT={p} CLOUDSDK_CORE_ACCOUNT=$CLOUDSDK_CORE_ACCOUNT CLOUDSDK_CORE_DISABLE_PROMPTS=1\nB={b}\n')
if not (d/'evalkey').exists():sp.run(['ssh-keygen','-q','-t','ed25519','-N','','-f',str(d/'evalkey')],check=True)
(d/'pubmeta').write_text('relaybench:'+(d/'evalkey.pub').read_text())
(d/'sshvm').write_text(P('../baselines/sshvm').read_text().replace('relay-base574-1215',name))
(d/'sshvm').chmod(0o700)
s=P('../baselines/launch.sh').read_text().replace('relay-base574-1215',name).replace('relaybase574','relaytalk'+job).replace('staged2','packed').replace('01CEBF-AD2E72-1F4EC7',bill).replace('4h','16h' if job=='scratch' else '6h').replace('$B/bundle.tar','$B/'+job+'/bundle.tar').replace('100GB','270GB' if job=='scratch' else '100GB')
if p=='e2e-nvfp4-edu-2':s=s.replace('--no-address','')
(d/'launch.sh').write_text(s)
s=P('../baselines/worker.sh').read_text().split('for arm in rag2 context;')[0].replace('YOUR_PROJECT',p).replace('gs://relay-baselines-574-PROJECT_NUMBER-1215',b+'/'+job).replace('mkdir -p banks rag2 context','mkdir -p banks out').replace('gcloud storage cp "$B/banks/*" banks/','gcloud storage cp "'+b+'/banks/'+('*' if job=='scratch' else '[0-9]" "'+b+'/banks/1[0-7]')+'" banks/')
if job=='mem':s=s.replace(' sha256sum -c checks',' gcloud storage cp "'+b+'/rlfinal.pt" .\n sha256sum -c checks')
if job=='scratch':
 s=s.replace(' sha256sum -c checks',' gcloud storage cp "'+b+'/plan.json" .\n sha256sum -c checks').replace('mount -t tmpfs -o size=95G,mode=0700 tmpfs /var/lib/relay574','mkdir -p /mnt/train; mount -t tmpfs -o size=100G,mode=0700 tmpfs /mnt/train')
 s+=P('scratch_worker.sh').read_text()
modes={'mem':'off shuffled trace plus64 plus256 plus512','rag':'rag4 rag8 rag16 ragplus64 ragplus256 ragplus512','scratch':'scratch'}[job]
s+="""
dirs="MODES"
mkdir -p $dirs
if gcloud storage ls "$B/progress.tar" >/dev/null 2>&1;then gcloud storage cp "$B/progress.tar" .;tar xf progress.tar;fi
publish(){
 tar cf progress.tar $dirs
 gcloud storage cp progress.tar "$B/progress.tar"
}
python SCRIPT &
pid=$!
while kill -0 "$pid" 2>/dev/null;do
 sleep 75
 publish || true
done
wait "$pid"
for dir in $dirs; do
 n=574
 case "$dir" in *plus*) n=64;;esac
 test "$(find "$dir" -name '*.json'|wc -l)" = "$n"
done
publish
""".replace('MODES',modes).replace('SCRIPT','rag_eval.py' if job=='rag' else 'memory_eval.py '+job)
(d/'worker.sh').write_text(s)
for script in ['worker.sh','launch.sh']:sp.run(['bash','-n',str(d/script)],check=True)

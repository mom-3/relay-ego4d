from pathlib import Path
s=Path('train.py').read_text()
s=s.replace('def lr(i):','''decay=max(1,round(.1*steps))
stable_end=steps-decay
def lr(i):''').replace(' return 1e-4*(.1+.9*.5*(1+math.cos(math.pi*(i-warm)/(steps-warm))))',''' if i<=stable_end:return 1e-4
 return 1e-4*0.1**((i-stable_end)/decay)''')
s=s.replace('def objective(s,g):','def objective(s,g,reduction="mean"):').replace('g.repeat_interleave(4))','g.repeat_interleave(4),reduction=reduction)')
s=s.replace(' totals=torch.zeros(5,',' diag=torch.zeros(3,device="cuda",dtype=torch.float64)\n totals=torch.zeros(5,')
s=s.replace('   loss=objective(s,g)','''   per=objective(s,g,"none").view(-1,4).mean(1)
   loss=per.mean()
   # The first four prediction states include only history and the generic prefix.
   pos=torch.arange(len(y),device=y.device)-torch.tensor(np.repeat(np.cumsum(lens)-lens,lens),device=y.device)
   early=pos<4
   diag+=torch.stack([(per*early).sum(),(per*~early).sum(),early.sum()])''')
s=s.replace(' emit(step=step,val_labels=k,',' a,b,m=diag.tolist()\n emit(step=step,early_loss=a/m,later_loss=b/(n-m),val_labels=k,')
s=s.replace('emit(total=steps,','emit(schedule="wsd_exp",warm=warm,stable_end=stable_end,decay=decay,total=steps,')
s=s.replace("def save(tag):","def save(tag):\n tag='wsd_'+tag").replace("dict(mem=mem.state_dict(),","dict(schedule='wsd_exp',mem=mem.state_dict(),")
s=s.replace("  if step%1000==0 or step==steps:","  if step==stable_end:save('stable')\n  if step%1000==0 or step==steps or step==stable_end:")
s=s.replace('   assert len(a) and len(z)',"""   assert len(a) and len(z)
   assert z[:3]==rt.encode('The camera wearer',add_special_tokens=False)""")
Path('train_wsd.py').write_text(s)

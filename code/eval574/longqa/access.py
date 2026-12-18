import urllib.request as u,urllib.error,json,os,shlex,re
from pathlib import Path
token=os.environ.get("HF_TOKEN") or os.environ["HUGGINGFACE_HUB_TOKEN"]
def fetch(path):
 try:
  with u.urlopen(u.Request('https://huggingface.co/'+path,headers={'Authorization':'Bearer '+token}),timeout=30) as r:return r.read()
 except urllib.error.HTTPError as e:print(path,e.code,e.headers.get('X-Error-Code'));return None
if __name__=='__main__':
 auth=fetch('api/whoami-v2')
 print('HF login valid',bool(auth))
 body=fetch('datasets/HourVideo/HourVideo/resolve/main/v1.0_release/json/dev_v1.0_annotations.json')
 if body:
  data=json.loads(body);print('dev loaded',type(data),len(data));Path('dev.json').write_bytes(body)

"""Public HWE-only GGUF inference + Jev smoke, no private content."""
import base64,hashlib,io,json,os,re,subprocess,sys,time,urllib.request
from pathlib import Path
from PIL import Image
from matplotlib.mathtext import math_to_image

ROOT=Path(sys.argv[1]);BIN=Path(sys.argv[2]);SDK=Path(sys.argv[3])
MODELS={
 'uni':('mradermacher/Uni-MuMER-Qwen3-VL-2B-GGUF',[
 ('Uni-MuMER-Qwen3-VL-2B.Q4_K_M.gguf','58c2c1bef97e81f930709b5d4bf9a6c4e07ae6d2717b111afccb38e4af15293c'),
 ('Uni-MuMER-Qwen3-VL-2B.mmproj-Q8_0.gguf','c3707b03a9e36ea82d90507a1d4e82f56528a3f19610696352b19c42ad2e750b')]),
 'jev':('openbmb/MiniCPM-OCR-Jev-gguf',[
 ('MiniCPM-OCR-Jev-Q4_K_M.gguf','f4921483b445b32c25c4c77ddca9f86e707b0f505ecc3dfef31e041dff6f4edb'),
 ('mmproj-model-f16.gguf','cad9364b900f79a90c12e371aa07a7cb901966c9f673262379c31b051eeb313a')])}
def download(kind):
 repo,files=MODELS[kind];d=ROOT/kind;d.mkdir(exist_ok=True)
 paths=[]
 for name,sha in files:
  p=d/name
  if not p.exists():subprocess.run(['curl','-fL','--retry','2','--max-time','240',f'https://huggingface.co/{repo}/resolve/main/{name}','-o',str(p)],check=True)
  with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
  assert h==sha,(name,h)
  paths.append(str(p))
 return paths
def request(port,path,payload=None,timeout=100):
 data=json.dumps(payload).encode() if payload is not None else None
 req=urllib.request.Request(f'http://127.0.0.1:{port}'+path,data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=timeout) as r:return json.load(r)
def wait(p,port,path,log):
 for _ in range(120):
  if p.poll() is not None:raise RuntimeError('START_FAILED '+Path(log).read_text()[-2500:])
  try:request(port,path,timeout=2);return
  except Exception:time.sleep(1)
 raise RuntimeError('START_TIMEOUT')
def start(kind,port):
 m,v=download(kind);log=ROOT/(kind+'.log')
 args=[str(BIN),'-m',m,'--mmproj',v,'-ngl','0','-c','8192','-t','4','--host','127.0.0.1','--port',str(port),'-np','1']
 p=subprocess.Popen(args,stdout=log.open('w'),stderr=subprocess.STDOUT)
 wait(p,port,'/health',log);return p
def stop(p):
 p.terminate()
 try:p.wait(10)
 except subprocess.TimeoutExpired:p.kill();p.wait()
def b64(p):return base64.b64encode(p.read_bytes()).decode()
def render(text):
 # Restricted MathText; unsupported expressions are not scored.
 s=text.strip()
 if s.startswith('$$') and s.endswith('$$'):s=s[2:-2]
 elif s.startswith('$') and s.endswith('$'):s=s[1:-1]
 if len(s)>500 or '\n' in s or '$' in s:raise ValueError('UNSUPPORTED')
 buf=io.BytesIO();math_to_image('$'+s+'$',buf,dpi=140,format='png',color='black')
 return base64.b64encode(buf.getvalue()).decode()
def norm(s):
 s=s.strip().strip('$').strip()
 s=re.sub(r'\\(?:left|right)\b','',s)
 s=re.sub(r'\{\s*([A-Za-z0-9])\s*\}',r'\1',s)
 return re.sub(r'\s+','',s)
images=sorted((ROOT/'images').glob('*.png'))[::4]
assert len(images)==6
base={x['id']:x['prediction'] for x in json.loads(Path('mumi50_baseline.json').read_text())}
pred={}
p=start('uni',18498)
try:
 for im in images:
  try:
   t=time.monotonic();res=request(18498,'/v1/chat/completions',{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+b64(im)}},{'type':'text','text':'Transcribe the handwritten mathematical expression into LaTeX. Output only the LaTeX, without solving or correcting it.'}]}],'temperature':0,'max_tokens':256},timeout=90)
   v=res['choices'][0];text=v['message']['content'];pred[im.stem]={'text':text,'finish_reason':v.get('finish_reason'),'elapsed':round(time.monotonic()-t,3)}
  except Exception as e:pred[im.stem]={'error':str(e)[:200]}
  print('MUMI50_UNI '+json.dumps({'id':im.stem,**pred[im.stem]}),flush=True)
finally:stop(p)
(ROOT/'uni.json').write_text(json.dumps(pred))
assert any(x.get('text') for x in pred.values())
# No references used in scoring. The prior baseline and new output are the only candidates.
scores={}
p=start('jev',18499)
sdklog=ROOT/'sdk.log';q=None
try:
 env=dict(os.environ,JEV_BACKEND_CONFIG='sdk/backends/llamacpp.yaml',HOST='127.0.0.1')
 q=subprocess.Popen(['bash','sdk/start_score.sh','18501','http://127.0.0.1:18499'],cwd=SDK,env=env,stdout=sdklog.open('w'),stderr=subprocess.STDOUT)
 wait(q,18501,'/healthz',sdklog)
 for im in images:
  row=[]
  for name,s in [('UniMERNet',base[im.stem]),('Uni-MuMER',pred[im.stem].get('text'))]:
   rec={'model':name,'text':s,'score':None}
   try:
    if not s:raise ValueError('MISSING')
    result=request(18501,'/v1/score',{'items':[{'original_image':b64(im),'render_image':render(s),'ocr_text':s}]},timeout=120)['results'][0]
    rec['score']=result.get('prob_1');rec['error']=result.get('error')
   except Exception as e:rec['error']=str(e)[:240]
   row.append(rec)
  scores[im.stem]=row
  print('MUMI50_JEV '+json.dumps({'id':im.stem,'candidates':row}),flush=True)
finally:
 if q:stop(q)
 stop(p)
# Ground truth is read only now.
truth=json.loads((ROOT/'truth.json').read_text())
metrics={'n':len(images),'baseline':0,'uni':0,'ranked':0,'rankedAvailable':0,'disagreements':0}
for im in images:
 k=im.stem;ref=truth[k]['label'];b=base[k];u=pred[k].get('text') or ''
 metrics['baseline']+=norm(b)==norm(ref);metrics['uni']+=norm(u)==norm(ref);metrics['disagreements']+=norm(b)!=norm(u)
 v=scores[k];chosen=max(v,key=lambda x:x['score']) if all(isinstance(x['score'],(float,int)) for x in v) else None
 if chosen:metrics['rankedAvailable']+=1;metrics['ranked']+=norm(chosen['text'])==norm(ref)
 print('MUMI50_ROW '+json.dumps({'id':k,'reference':ref,'baseline':b,'uni':u,'scores':v,'ranked':chosen,'publishAllowed':False}),flush=True)
print('MUMI50_METRICS '+json.dumps(metrics),flush=True)
(ROOT/'comparison.json').write_text(json.dumps({'metrics':metrics,'predictions':pred,'scores':scores}))

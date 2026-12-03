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
MODELS['ocr']=('openbmb/MiniCPM-OCR-1.0-gguf',[
 ('MiniCPM-OCR-1_0-Q4_K_M.gguf','c80a703400633f298cc2fddf6d493a541be36918c0801c0b1bf3f14c5703ce49'),
 ('mmproj-model-f16-4x.gguf','ceed82261b3b1380c3165f8b37c10117a50093be1362cbfeeb692fa036444682')])
images=sorted((ROOT/'images').glob('*.png'))[::4];assert len(images)==6
pred={}
p=start('ocr',18498)
try:
 for im in images:
  try:
   t=time.monotonic();res=request(18498,'/v1/chat/completions',{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+b64(im)}},{'type':'text','text':'Formula Recognition:'}]}],'temperature':0,'max_tokens':256},timeout=90)
   v=res['choices'][0];pred[im.stem]={'text':v['message']['content'],'finish_reason':v.get('finish_reason'),'elapsed':round(time.monotonic()-t,3)}
  except Exception as e:pred[im.stem]={'error':str(e)[:200]}
  print('MUMI50_OCR '+json.dumps({'id':im.stem,**pred[im.stem]}),flush=True)
finally:stop(p)
truth=json.loads((ROOT/'truth.json').read_text())
n=sum(norm(v.get('text') or '')==norm(truth[k]['label']) for k,v in pred.items() if v.get('finish_reason')=='stop')
print('MUMI50_OCR_METRICS '+json.dumps({'n':len(pred),'normalizedExact':n}),flush=True)
assert any(x.get('text') for x in pred.values())

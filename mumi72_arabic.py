"""Comparative public Arabic handwriting experiment. No private inputs."""
import base64,hashlib,io,json,os,re,subprocess,sys,time,urllib.request,zipfile,unicodedata
from pathlib import Path
from PIL import Image
ROOT=Path(sys.argv[1]);ROOT.mkdir(parents=True,exist_ok=True);BIN=Path(sys.argv[2]);kind=sys.argv[3]
models={
 'qwen':('Qwen/Qwen3-VL-4B-Instruct-GGUF','bdc46888d3da9c4578c765ca9eb9f5a385a64e6c','Qwen3VL-4B-Instruct-Q4_K_M.gguf','mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf'),
 'nuqta-small':('SalahALHaismawi/Nuqta-Arabic-OCR-0.8B-GGUF','4f72054','nuqta-ocr-0.8b-Q4_K_M.gguf','nuqta-ocr-0.8b-mmproj-f16.gguf'),
 'nuqta-large':('SalahALHaismawi/Nuqta-Arabic-OCR-4B-GGUF','main','nuqta-ocr-4b-Q4_K_M.gguf','nuqta-ocr-4b-mmproj-f16.gguf'),
 'minicpm':('openbmb/MiniCPM-OCR-1.0-gguf','main','MiniCPM-OCR-1_0-Q4_K_M.gguf','mmproj-model-f16-4x.gguf')}
def fetch(url):
 with urllib.request.urlopen(url,timeout=60) as resp:return json.load(resp)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def download(url,p,expected=None):
 subprocess.run(['curl','-fsSL','--retry','2','--max-time','240',url,'-o',str(p)],check=True)
 h=sha(p)
 if expected and h!=expected:raise RuntimeError('HASH_MISMATCH')
 return h
# Exactly three deterministic public KHATT validation lines. No scripts from dataset executed.
rev='81100fc2236d194fe2a3fd9911702c6c5cf62ff2'
zpath=ROOT/'validation.zip'
archive_sha=download('https://huggingface.co/datasets/benhachem/KHATT/resolve/'+rev+'/data/validation.zip',zpath)
with zipfile.ZipFile(zpath) as z:
 files=[f for f in z.namelist() if not f.startswith('__MACOSX/') and not f.endswith('/')]
 labels={Path(f).stem:f for f in files if f.lower().endswith('.txt')}
 pairs=sorted((f,labels[Path(f).stem]) for f in files if f.lower().endswith(('.tif','.tiff','.png','.jpg')) and Path(f).stem in labels)
 assert len(pairs)>=3,('NO_PAIRS',len(pairs),files[:12])
 selected=[pairs[i] for i in (0,len(pairs)//2,len(pairs)-1)]
 samples=[]
 for f,label in selected:
  im=Image.open(io.BytesIO(z.read(f))).convert('RGB')
  b=io.BytesIO();im.save(b,format='PNG');img=b.getvalue()
  samples.append((f,img,z.read(label).decode('utf-8-sig').strip()))
print('MUMI72_DATA '+json.dumps({'archive_sha256':archive_sha,'revision':rev,'samples':[{'id':f,'sha256':hashlib.sha256(im).hexdigest()} for f,im,_ in samples]}),flush=True)
repo,revision,mname,vname=models[kind]
info=fetch('https://huggingface.co/api/models/'+repo+'/revision/'+revision+'?blobs=true')
fullrev=info['sha'];files={f['rfilename']:f for f in info['siblings']}
weights=[]
for name in [mname,vname]:
 expected=files[name].get('lfs',{}).get('sha256')
 assert expected and len(expected)==64,('MISSING_LFS_HASH',name)
 p=ROOT/name;download('https://huggingface.co/'+repo+'/resolve/'+fullrev+'/'+name,p,expected)
 weights.append(str(p))
print('MUMI72_MODEL '+json.dumps({'kind':kind,'revision':fullrev,'weights':[{'name':n,'sha256':files[n]['lfs']['sha256']} for n in [mname,vname]]}),flush=True)
log=ROOT/'server.log';args=[str(BIN),'-m',weights[0],'--mmproj',weights[1],'-ngl','0','-c','8192','-t','4','--host','127.0.0.1','--port','18498','-np','1']
if kind.startswith('nuqta'):args+=['--image-max-tokens','4096']
proc=subprocess.Popen(args,stdout=log.open('w'),stderr=subprocess.STDOUT)
def req(path,payload=None,timeout=10):
 data=json.dumps(payload).encode() if payload else None
 with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:18498'+path,data=data,headers={'Content-Type':'application/json'}),timeout=timeout) as resp:return json.load(resp)
def norm(t):return ''.join(unicodedata.normalize('NFC',t).split())
def lev(a,b):
 v=list(range(len(b)+1))
 for i,c in enumerate(a):
  w=[i+1]
  for j,d in enumerate(b):w.append(min(w[-1]+1,v[j+1]+1,v[j]+(c!=d)))
  v=w
 return v[-1]
preds=[]
try:
 for i in range(120):
  if proc.poll() is not None:raise RuntimeError(log.read_text()[-3500:])
  try:req('/health',timeout=2);break
  except Exception:time.sleep(1)
 else:raise RuntimeError('SERVER_TIMEOUT')
 prompt='OCR:' if kind=='minicpm' else 'Transcribe the Arabic text in this image exactly as written. Include only the diacritics (tashkeel) that are visible in the image. Do not correct or translate. Output only the transcription.'
 for f,im,_ in samples:
  t=time.monotonic()
  res=req('/v1/chat/completions',{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(im).decode()}},{'type':'text','text':prompt}]}],'temperature':0,'max_tokens':256},timeout=120)
  choice=res['choices'][0];p={'id':f,'sha256':hashlib.sha256(im).hexdigest(),'text':choice['message']['content'],'finish_reason':choice.get('finish_reason'),'seconds':round(time.monotonic()-t,3)}
  preds.append(p);print('MUMI72_RAW '+json.dumps(p,ensure_ascii=True),flush=True)
finally:
 proc.terminate()
 try:proc.wait(10)
 except subprocess.TimeoutExpired:proc.kill()
# Reference scoring after inference only. NFC and whitespace normalization; diacritics retained.
total=errors=exact=0
for p,(_,_,ref) in zip(preds,samples):
 n=norm(ref);s=norm(p['text']);e=lev(n,s);total+=len(n);errors+=e;exact+=n==s
 print('MUMI72_ROW '+json.dumps({**p,'reference':ref,'errors':e,'reference_chars':len(n),'exact':n==s},ensure_ascii=True),flush=True)
print('MUMI72_METRICS '+json.dumps({'model':kind,'attempted':len(samples),'returned':len(preds),'complete':sum(p['finish_reason']=='stop' for p in preds),'exact':exact,'errors':errors,'reference_chars':total,'cer':errors/total,'mean_seconds':sum(p['seconds'] for p in preds)/len(preds)}),flush=True)

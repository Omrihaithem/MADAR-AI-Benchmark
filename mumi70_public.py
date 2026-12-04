"""Public-only Qwen3-VL whole-page evaluation. No private inputs."""
import base64, hashlib, io, json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path
from PIL import Image
ROOT=Path(sys.argv[1]);ROOT.mkdir(parents=True,exist_ok=True)
BIN=Path(sys.argv[2])
MODEL='https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/bdc46888d3da9c4578c765ca9eb9f5a385a64e6c/'
DATA='https://huggingface.co/datasets/opendatalab/OmniDocBench/resolve/ffae861c9d066239d0fd272ec731dbc9afc29960/'
def download(url,path,sha=None):
 subprocess.run(['curl','-fL','--retry','2','--max-time','240',url,'-o',str(path)],check=True)
 with path.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
 if sha and h!=sha:raise RuntimeError('HASH_MISMATCH')
 return h
m=ROOT/'model.gguf';v=ROOT/'vision.gguf'
download(MODEL+'Qwen3VL-4B-Instruct-Q4_K_M.gguf',m,'66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a')
download(MODEL+'mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf',v,'30ba2c7dd3127a4561b6cba9d13d0f711c91bdb38742e2f56d73c8cb596bd06d')
a=ROOT/'annotation.json';annhash=download(DATA+'OmniDocBench.json',a)
rows=json.loads(a.read_text())
def attr(r):return r['page_info'].get('page_attribute',{})
def useful(r):return [b for b in r['layout_dets'] if not b.get('ignore') and b.get('category_type') in ('title','text_block','equation_isolated','equation_semantic','equation_explanation','list_group')]
notes=[r for r in rows if attr(r).get('data_source')=='note' and 2<=len(useful(r))<=15]
assert notes,'NO_NOTES'
# Prefer notes with math; then English, then stable image_path. No selection by model score.
notes.sort(key=lambda r:(not any(b['category_type'].startswith('equation') for b in useful(r)),attr(r).get('language')!='english',r['page_info']['image_path']))
row=notes[0];name=Path(row['page_info']['image_path']).name
from urllib.parse import quote
p=ROOT/'source.jpg';sourcehash=download(DATA+'images/'+quote(name),p)
im=Image.open(p).convert('RGB');buf=io.BytesIO();im.save(buf,format='PNG');data=buf.getvalue()
meta={'dataset':'opendatalab/OmniDocBench','revision':'ffae861c9d066239d0fd272ec731dbc9afc29960','image':name,'annotation_sha256':annhash,'source_sha256':sourcehash,'input_sha256':hashlib.sha256(data).hexdigest(),'size':im.size,'attributes':attr(row),'reference_blocks':len(useful(row))}
print('MUMI70_META '+json.dumps(meta,ensure_ascii=True),flush=True)
log=ROOT/'server.log';proc=subprocess.Popen([str(BIN),'-m',str(m),'--mmproj',str(v),'-ngl','0','-c','16384','-t','4','--host','127.0.0.1','--port','18498','-np','1'],stdout=log.open('w'),stderr=subprocess.STDOUT)
def req(path,payload=None,timeout=10):
 data=json.dumps(payload).encode() if payload else None
 with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:18498'+path,data=data,headers={'Content-Type':'application/json'}),timeout=timeout) as resp:return json.load(resp)
try:
 for i in range(120):
  if proc.poll() is not None:raise RuntimeError(log.read_text()[-3000:])
  try:req('/health',timeout=2);break
  except Exception:time.sleep(1)
 else:raise RuntimeError('SERVER_TIMEOUT')
 prompt='Read the entire original handwritten page as a single document. Transcribe all visible text faithfully in reading order, preserving the original language, symbols, equations, line breaks, errors and crossed-out content. Use LaTeX math delimiters. Do not solve, translate, correct, or invent missing text. Mark unclear text [unclear]. Return transcription only.'
 t=time.monotonic()
 result=req('/v1/chat/completions',{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(data).decode()}},{'type':'text','text':prompt}]}],'temperature':0,'max_tokens':2048},timeout=420)
 choice=result['choices'][0];out={'text':choice['message']['content'],'finish_reason':choice.get('finish_reason'),'elapsed':round(time.monotonic()-t,3),'usage':result.get('usage'),'meta':meta}
 print('MUMI70_OUTPUT '+json.dumps(out,ensure_ascii=True),flush=True)
 assert out['text'] and out['finish_reason']=='stop','INCOMPLETE_GENERATION'
 # Read annotation text only after inference; preserve raw output.
 refs=[{'category':b['category_type'],'order':b.get('order'),'text':b.get('latex') or b.get('text') or ''} for b in useful(row)]
 print('MUMI70_REFS '+json.dumps(refs,ensure_ascii=True),flush=True)
 (ROOT/'result.json').write_text(json.dumps({'output':out,'reference':refs},ensure_ascii=False))
finally:
 proc.terminate()
 try:proc.wait(10)
 except subprocess.TimeoutExpired:proc.kill()

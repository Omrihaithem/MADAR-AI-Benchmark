"""Public-only Qwen3-VL whole-page evaluation. No private inputs."""
import base64, hashlib, io, json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path
from PIL import Image
ROOT=Path(sys.argv[1]);ROOT.mkdir(parents=True,exist_ok=True)

MODEL='https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/bdc46888d3da9c4578c765ca9eb9f5a385a64e6c/'
DATA='https://huggingface.co/datasets/opendatalab/OmniDocBench/resolve/ffae861c9d066239d0fd272ec731dbc9afc29960/'
def download(url,path,sha=None):
 subprocess.run(['curl','-fL','--retry','2','--max-time','240',url,'-o',str(path)],check=True)
 with path.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
 if sha and h!=sha:raise RuntimeError('HASH_MISMATCH')
 return h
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
print('MUMI70_PADDLE_META '+json.dumps(meta,ensure_ascii=True),flush=True)

from paddleocr import PaddleOCRVL
import paddle
print('MUMI70_PADDLE_VERSION '+paddle.__version__,flush=True)
t=time.monotonic()
pipeline=PaddleOCRVL(pipeline_version="v1.8",device="cpu",use_layout_deform=False)
pages=list(pipeline.predict(str(p)))
assert len(pages)==1
pages[0].save_to_json(save_path=str(ROOT/'out'))
pages[0].save_to_markdown(save_path=str(ROOT/'out'))
files=list((ROOT/'out').rglob('*.md'));assert len(files)==1,files
text=files[0].read_text()
print('MUMI70_PADDLE_OUTPUT '+json.dumps({'text':text,'elapsed_including_init':round(time.monotonic()-t,3),'meta':meta},ensure_ascii=True),flush=True)
assert text.strip()

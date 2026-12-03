"""Public, synthetic / public-dataset development benchmark. No MADAR private code or data."""
import argparse
import json
import os
import re
import time
from pathlib import Path

def norm(s):
    s=re.sub(r"\\(?:left|right)(?![A-Za-z])","",s)
    s=re.sub(r"\\cdot(?![A-Za-z])",lambda _:r"\times",s)
    s=re.sub(r"\s+","",s)
    return re.sub(r"([_^])\{([0-9A-Za-z])\}",r"\1\2",s)

def plausible(s):
    if not isinstance(s,str) or not s.strip() or len(s)>4000:return False
    t=norm(s)
    if not t or t[0] in "_^" or t[-1] in "_^":return False
    depth=0
    for ch in t:
        if ch=="{":depth+=1
        elif ch=="}":depth-=1
        if depth<0:return False
    return depth==0

def consensus(rows):
    # Same-model views are correlated. Require all three valid and exactly
    # matching under the frozen presentation metric. Never consult truth.
    if len(rows)!=3 or any(r.get("status")!="candidate" or not plausible(r.get("prediction")) for r in rows):
        return {"status":"abstain","reason":"invalid-or-missing-view"}
    if len({norm(r["prediction"]) for r in rows})!=1:
        return {"status":"abstain","reason":"disagreement"}
    return {"status":"candidate","prediction":rows[0]["prediction"]}

def generate(root):
    import numpy as np
    from PIL import Image,ImageOps,ImageFilter
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import mathtext
    from sklearn.datasets import load_digits
    root.mkdir(parents=True,exist_ok=False)
    images=root/"images";images.mkdir()
    truth={}
    def save(id,im,label,kind):
        im.convert("RGB").save(images/(id+".png"))
        truth[id]={"label":label,"kind":kind}
    rng=np.random.default_rng(20261203)
    formulas=[r"9^{13}",r"6^2\times7^2",r"\frac{2x-1}{5}",r"\sqrt{29}-3",r"8y+2=34",r"(4^3+2)^2",r"\frac{3}{7}+\frac{2}{9}",r"10^{2025}",r"a^2+b^2=c^2",r"\sqrt{\frac{25}{9}}",r"(-7)^2",r"3^{2+4}"]
    for i,s in enumerate(formulas):
        from io import BytesIO
        buf=BytesIO();mathtext.math_to_image("$"+s+"$",buf,dpi=180,format="png",color="black")
        buf.seek(0)
        im=Image.open(buf).convert("RGB")
        save(f"p{i:02}",im,s,"printed")
        # Distortions approximate some capture defects; they are not handwriting.
        noisy=ImageOps.colorize(ImageOps.grayscale(im),black=(55,60,100),white=(230,224,208))
        noisy=noisy.rotate(float(rng.uniform(-4,4)),resample=Image.Resampling.BICUBIC,expand=True,fillcolor=(230,224,208)).filter(ImageFilter.GaussianBlur(.7))
        arr=np.asarray(noisy,dtype=np.float32)+rng.normal(0,3,size=np.asarray(noisy).shape)
        save(f"n{i:02}",Image.fromarray(np.clip(arr,0,255).astype("uint8")),s,"degraded-print")
    d=load_digits()
    # Disjoint source indices across isolated and composed samples.
    chosen={k:rng.choice(np.flatnonzero(d.target==k),4,replace=False).tolist() for k in range(10)}
    def glyph(index,size):
        a=np.asarray(255*(1-d.images[index]/16),dtype="uint8")
        return Image.fromarray(a).resize((size,size),Image.Resampling.BICUBIC)
    for k in range(10):
        for j in range(2):
            im=ImageOps.expand(glyph(chosen[k][j],64),border=12,fill=255)
            save(f"d{k}{j}",im,str(k),"public-handwritten-digit")
    for k in range(10):
        # Digit glyphs are handwritten; expression layout is programmatic.
        e=(k+3)%10
        im=Image.new("L",(112,105),255)
        im.paste(glyph(chosen[k][2],64),(10,30))
        im.paste(glyph(chosen[e][3],32),(70,8))
        save(f"h{k}",im,str(k)+"^"+str(e),"composed-handwritten-power")
    (root/"truth.json").write_text(json.dumps(truth,indent=2))
    print("Generated",len(truth),"images; no personal data.")

def infer(root,upstream):
    import torch
    from PIL import Image,ImageOps
    import yaml
    from unimernet.common.config import Config
    import unimernet.tasks as tasks
    from unimernet.processors import load_processor
    os.chdir(upstream)
    cfgdata=yaml.safe_load(Path("configs/demo.yaml").read_text())
    cfgdata["model"]["model_config"]["model_name"]="./models/unimernet_tiny"
    cfgdata["model"]["pretrained"]="./models/unimernet_tiny/unimernet_tiny.pth"
    cfgdata["model"]["tokenizer_config"]["path"]="./models/unimernet_tiny"
    cfgdata["run"].update(device="cpu",distributed=False,world_size=1,batch_size_eval=1,batch_size_train=1,num_workers=0)
    Path("madar-adaptive.yaml").write_text(yaml.safe_dump(cfgdata))
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    cfg=Config(argparse.Namespace(cfg_path="madar-adaptive.yaml",options=None))
    model=tasks.setup_task(cfg).build_model(cfg).to("cpu").eval()
    proc=load_processor("formula_image_eval",cfg.config.datasets.formula_rec_eval.vis_processor.eval)
    out={}
    for p in sorted((root/"images").glob("*.png")):
        with Image.open(p) as im:
            raw=im.convert("RGB")
        gray=ImageOps.autocontrast(ImageOps.grayscale(raw),cutoff=1)
        variants=[raw,ImageOps.expand(gray,border=12,fill=255).convert("RGB"),
                  ImageOps.expand(gray.resize((gray.width*2,gray.height*2),Image.Resampling.BICUBIC),border=16,fill=255).convert("RGB")]
        rows=[]
        for im in variants:
            start=time.monotonic()
            try:
                with torch.inference_mode():s=model.generate({"image":proc(im).unsqueeze(0)})["pred_str"][0]
                if not isinstance(s,str) or not s.strip() or len(s)>4000:raise ValueError("bad output")
                row={"status":"candidate","prediction":s}
            except Exception as e:row={"status":"abstain","errorType":type(e).__name__}
            row["elapsedMs"]=round((time.monotonic()-start)*1000)
            rows.append(row)
        out[p.stem]={"baseline":rows[0],"consensus":consensus(rows),"views":rows}
        print("Processed",p.stem,flush=True)
    (root/"predictions.json").write_text(json.dumps(out))

def evaluate(root):
    truth=json.loads((root/"truth.json").read_text())
    preds=json.loads((root/"predictions.json").read_text())
    if set(truth)!=set(preds):raise ValueError("incomplete sample coverage")
    groups={}
    for key,ref in truth.items():
        group=groups.setdefault(ref["kind"],{m:{"correct":0,"wrong":0,"abstain":0} for m in ("baseline","consensus")})
        for method in group:
            row=preds[key][method]
            status="abstain" if row["status"]=="abstain" else "correct" if norm(row["prediction"])==norm(ref["label"]) else "wrong"
            group[method][status]+=1
        print(json.dumps({"id":key,**ref,**preds[key]}))
    for kind,methods in groups.items():
        for method,c in methods.items():
            n=sum(c.values()); accepted=c["correct"]+c["wrong"]
            c.update(n=n,coverage=accepted/n,accuracyAmongCandidates=c["correct"]/accepted if accepted else None)
    total={"scope":"new printed/degraded images, public isolated digit glyphs, and programmatically composed powers; not classroom scripts","groups":groups,"automaticGradingAllowed":False,"stagingReleaseAllowed":False}
    print("MADAR_METRICS "+json.dumps(total))
    if not any(x["baseline"]["correct"]+x["baseline"]["wrong"] for x in groups.values()):raise ValueError("no candidates")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["generate","infer","evaluate"]);p.add_argument("root",type=Path);p.add_argument("--upstream",type=Path)
    a=p.parse_args();root=a.root.resolve()
    if a.mode=="generate":generate(root)
    elif a.mode=="infer":infer(root,a.upstream.resolve())
    else:evaluate(root)

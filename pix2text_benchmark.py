"""Free public-only Pix2Text MFR comparison, no private manuscript or service."""
import json, time, resource, sys
from pathlib import Path
from adaptive_benchmark import norm, plausible
MODEL="breezedeus/pix2text-mfr-1.5"
REV="1cef9f0bdcd6a4c63df7de1311fb0894593340cc"

def infer(root):
    import torch
    from PIL import Image
    from transformers import TrOCRProcessor
    from optimum.onnxruntime import ORTModelForVision2Seq
    from huggingface_hub import snapshot_download
    import onnxruntime
    torch.set_num_threads(2)
    model_dir=snapshot_download(MODEL,revision=REV,allow_patterns=["*.json","*.onnx"])
    opts=onnxruntime.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    processor=TrOCRProcessor.from_pretrained(model_dir,local_files_only=True)
    model=ORTModelForVision2Seq.from_pretrained(model_dir,provider="CPUExecutionProvider",use_cache=False,session_options=opts,local_files_only=True)
    out={}
    for p in sorted((root/"images").glob("*.png")):
        start=time.monotonic()
        with Image.open(p) as img:
            pixels=processor(images=img.convert("RGB"),return_tensors="pt").pixel_values
        with torch.inference_mode():
            ids=model.generate(pixels,max_new_tokens=128)
        s=processor.batch_decode(ids,skip_special_tokens=True)[0]
        row={"status":"candidate","prediction":s} if plausible(s) else {"status":"abstain"}
        row["elapsedMs"]=round((time.monotonic()-start)*1000)
        out[p.stem]=row
        print("P2T_PRED",json.dumps({"id":p.stem,**row}),flush=True)
    (root/"pix2text-predictions.json").write_text(json.dumps(out))

def evaluate(root):
    truth=json.loads((root/"truth.json").read_text())
    out=json.loads((root/"pix2text-predictions.json").read_text())
    if set(out)!=set(truth) or len(out)!=54:raise ValueError("incomplete manifest")
    groups={}
    for k,r in truth.items():
        c=groups.setdefault(r["kind"],{"correct":0,"wrong":0,"abstain":0})
        p=out[k]
        s="abstain" if p["status"]=="abstain" else "correct" if norm(p["prediction"])==norm(r["label"]) else "wrong"
        c[s]+=1
        print("P2T_RESULT",json.dumps({"id":k,"label":r["label"],**p,"result":s}))
    total={k:sum(c[k] for c in groups.values()) for k in ("correct","wrong","abstain")}
    print("P2T_METRICS",json.dumps({"groups":groups,"total":total,"model":MODEL,"revision":REV,"scope":"54 generated/public expression crops only, not pages","stagingReleaseAllowed":False}))
if __name__=="__main__":
    root=Path(sys.argv[2])
    if sys.argv[1]=="infer":infer(root)
    elif sys.argv[1]=="evaluate":evaluate(root)
    else:raise ValueError("unknown mode")

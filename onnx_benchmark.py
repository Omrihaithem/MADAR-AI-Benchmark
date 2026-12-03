"""Export verified official weights and measure separate ONNX CPU inference."""
import argparse
import json
import os
import sys
from pathlib import Path

def export(runtime):
    import torch
    sys.path.insert(0,str(runtime))
    import convert_to_onnx as c
    from unimernet.models.unimernet.encoder_decoder import DonutEncoderDecoder,DonutTokenizer
    torch.set_num_threads(4)
    tok=DonutTokenizer(str(c.MODEL_DIR))
    model=DonutEncoderDecoder(str(c.MODEL_DIR),num_tokens=len(tok),bos_token_id=tok.bos_token_id,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
    state=torch.load(str(c.WEIGHTS_PATH),map_location="cpu",weights_only=True)
    state=state.get("model",state)
    # Same mapping as upstream exporter, but fail on missing model weights.
    state={k.removeprefix("model.model.") if k.startswith("model.model.") else k:v for k,v in state.items()}
    missing,unexpected=model.model.load_state_dict(state,strict=False)
    print("EXPORT_KEYS",json.dumps({"missing":missing,"unexpected":unexpected}))
    if missing:raise RuntimeError("incomplete export weight loading")
    model.eval()
    with torch.no_grad():
        c.export_encoder(model)
        c.export_decoder(model,tok)
        c.export_decoder_with_past(model,tok)
    print("ONNX_BYTES",json.dumps({p.name:p.stat().st_size for p in c.ARTIFACTS_DIR.glob("*.onnx")}))
def infer(root,runtime):
    import time
    from PIL import Image
    sys.path.insert(0,str(runtime))
    from pure_onnx_unimernet import OnnxUnimerNet
    model=OnnxUnimerNet(artifacts_dir=runtime/"artifacts",tokenizer_path=runtime/"models/unimernet_tiny",providers=["CPUExecutionProvider"],max_new_tokens=128,num_threads=4)
    out={}
    for p in sorted((root/"images").glob("*.png")):
        start=time.monotonic()
        try:
            with Image.open(p) as im:r=model.recognize(im.convert("RGB"))
            if r.get("eos_reached") is not True or not r.get("latex","").strip():raise ValueError("incomplete decoding")
            row={"status":"candidate","prediction":r["latex"]}
        except Exception as e:row={"status":"abstain","errorType":type(e).__name__}
        row["elapsedMs"]=round((time.monotonic()-start)*1000)
        out[p.stem]=row
    (root/"onnx.json").write_text(json.dumps(out))
def evaluate(root):
    from adaptive_benchmark import norm
    truth=json.loads((root/"truth.json").read_text())
    preds=json.loads((root/"onnx.json").read_text())
    assert set(truth)==set(preds)
    groups={}
    for k,ref in truth.items():
        row=preds[k]
        c=groups.setdefault(ref["kind"],dict(correct=0,wrong=0,abstain=0))
        s="abstain" if row["status"]=="abstain" else "correct" if norm(row["prediction"])==norm(ref["label"]) else "wrong"
        c[s]+=1
        print(json.dumps({"id":k,"label":ref["label"],"result":s,**row}))
    print("ONNX_METRICS "+json.dumps({"groups":groups,"automaticGradingAllowed":False,"stagingReleaseAllowed":False}))
    assert any(x["correct"]+x["wrong"] for x in groups.values()),"no valid inference"
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["export","infer","evaluate"]);p.add_argument("root",type=Path);p.add_argument("--runtime",type=Path)
    a=p.parse_args()
    if a.mode=="export":export(a.runtime.resolve())
    elif a.mode=="infer":infer(a.root.resolve(),a.runtime.resolve())
    else:evaluate(a.root.resolve())

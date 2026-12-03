"""Select a deterministic sample from the official HWE test archive. No private data."""
import hashlib,json,random,sys,zipfile
from pathlib import Path,PurePosixPath
from PIL import Image
from io import BytesIO

archive,root=map(Path,sys.argv[1:3])
h=hashlib.sha256()
with archive.open("rb") as f:
    for chunk in iter(lambda:f.read(1048576),b""):h.update(chunk)
assert h.hexdigest()=="69cf3eab39433ac67e0e0996bb0dcf1f26b24906264285a107cd1e5f3a65c7e8"
with zipfile.ZipFile(archive) as z:
    paths=z.namelist()
    files=[p for p in paths if PurePosixPath(p).name.lower()=="hwe.txt" and "__MACOSX" not in p]
    assert len(files)==1,files
    label_path=files[0]
    parent=PurePosixPath(label_path).parent
    lines=z.read(label_path).decode("utf-8-sig").splitlines()
    valid=[]
    for i,label in enumerate(lines):
        image=str(parent/"hwe"/f"{i:07d}.png")
        if image in paths and label.strip():valid.append((i,image,label.strip()))
    assert len(valid)>=24
    chosen=sorted(random.Random(20261203).sample(valid,24))
    root.mkdir(parents=True,exist_ok=False)
    (root/"images").mkdir()
    labels={}
    for i,p,label in chosen:
        key=f"hwe-{i:07d}"
        assert z.getinfo(p).file_size<10*1024*1024
        with Image.open(BytesIO(z.read(p))) as im:
            assert max(im.size)<=4000
            im.convert("RGB").save(root/"images"/(key+".png"))
        labels[key]={"label":label,"kind":"official-HWE"}
    (root/"truth.json").write_text(json.dumps(labels))
    print("HWE sample selected",len(labels),"from",len(valid),"valid labeled images")

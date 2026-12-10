"""Content identity for local model components, not a license or authenticity proof."""
import hashlib
from pathlib import Path


def fingerprint(root,components):
    root=Path(root)
    h=hashlib.sha256()
    for component in sorted(components):
        folder=root/component
        files=sorted(p for p in folder.rglob("*") if p.is_file())
        if not files: raise ValueError(f"missing model component: {component}")
        for p in files:
            name=p.relative_to(root).as_posix().encode()
            d=hashlib.sha256()
            with p.open("rb") as stream:
                for block in iter(lambda:stream.read(8<<20),b""): d.update(block)
            h.update(len(name).to_bytes(4,"big")); h.update(name); h.update(d.digest())
    return h.hexdigest()


COMPONENTS=("unet","scheduler","vae","tokenizer","text_encoder")

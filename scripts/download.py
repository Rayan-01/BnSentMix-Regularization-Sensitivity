"""Fetch pinned datasets or checkpoint files into the ignored work directory."""

import argparse
import hashlib
from pathlib import Path

import requests

WORK = Path(__file__).resolve().parents[1] / "work"


def fetch(name, resource, expected):
    dst = WORK / name
    dst.parent.mkdir(parents=True, exist_ok=True)

    def matches(p):
        with p.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == expected

    if dst.exists():
        if not matches(dst):
            raise ValueError(f"Unexpected existing file {dst}. Move it aside and retry.")
        print("Verified", name)
        return
    part = dst.with_suffix(dst.suffix + ".part")
    with requests.get("https://huggingface.co/" + resource, timeout=120, stream=True) as r:
        r.raise_for_status()
        with part.open("wb") as out:
            if name == "dataset.csv":
                out.write(r.content.replace(b"\r\n", b"\n"))
            else:
                for block in r.iter_content(1024 * 1024):
                    out.write(block)
    if not matches(part):
        raise ValueError(f"Unexpected SHA-256 for {name}")
    part.replace(dst)
    print("Downloaded and verified", name)


if __name__ == "__main__":
    files = {
        "bn": [
            [
                "dataset.csv",
                "datasets/aplycaebous/BnSentMix/resolve/0e6d8a275ce4a54c428dff018577342e7d741a3d/dataset.csv",
                "ada215d4d0e21627543bfbf048880ac4e5e89f8135c5c75df9150ff24f25e9ad",
            ]
        ],
        "sent": [
            [
                "Train.csv",
                "datasets/khondoker/SentNoB/resolve/7f9ab8ccd02457b79cd15d300fc1f0eece47b81b/Train.csv",
                "2755f05aaa3198b7d7e00241974362a770a4467267048a3956b18ef95116377e",
            ]
        ],
        "model": [
            [
                "banglishbert/config.json",
                "csebuetnlp/banglishbert/resolve/88f2777acd65160b2a6c07e5ffef2d232daadf87/config.json",
                "2d7660672c892fe392034ded19b9fa7aa2d77ed5f426fa94e248ecd8483889e2",
            ],
            [
                "banglishbert/pytorch_model.bin",
                "csebuetnlp/banglishbert/resolve/88f2777acd65160b2a6c07e5ffef2d232daadf87/pytorch_model.bin",
                "5025796c2b863a38a8cb8d94bc321a42cfb4bd3f89a0912ac901e5084a4605ef",
            ],
            [
                "banglishbert/special_tokens_map.json",
                "csebuetnlp/banglishbert/resolve/88f2777acd65160b2a6c07e5ffef2d232daadf87/special_tokens_map.json",
                "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
            ],
            [
                "banglishbert/tokenizer_config.json",
                "csebuetnlp/banglishbert/resolve/88f2777acd65160b2a6c07e5ffef2d232daadf87/tokenizer_config.json",
                "0f5d257b81eece9884e4b6524cc1806bb256972f4bab32e875b042ab13d9c358",
            ],
            [
                "banglishbert/vocab.txt",
                "csebuetnlp/banglishbert/resolve/88f2777acd65160b2a6c07e5ffef2d232daadf87/vocab.txt",
                "b6e8bf363c8fd22f12bc3f11b02d1dafe5d83e355cbb265ab8da626382d78f29",
            ],
        ],
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=list(files))
    for key in parser.parse_args().groups:
        for item in files[key]:
            fetch(*item)

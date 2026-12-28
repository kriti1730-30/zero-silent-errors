"""Packs the code into one Kaggle notebook, so nothing has to be uploaded beside it.

python kaggle/build.py weights --user YOUR_KAGGLE_NAME
python kaggle/build.py looks   --user YOUR_KAGGLE_NAME      no GPU, once: a fingerprint of every picture, to find repeats
python kaggle/build.py data    --user YOUR_KAGGLE_NAME      no GPU: makes the pages that all the others read
python kaggle/build.py smoke   --user YOUR_KAGGLE_NAME
python kaggle/build.py base    --user YOUR_KAGGLE_NAME --shard 0/2
python kaggle/build.py base    --user YOUR_KAGGLE_NAME --shard 0/2 --then honesty damage --until 2026-12-28T06:00      one place in Kaggle's queue, three plans
python kaggle/build.py repair:36 --user YOUR_KAGGLE_NAME --then samples::1/2 --until 2026-12-28T11:35 --go-on      36 minutes for the first plan, only one half of the pages for the second, nothing twice
python kaggle/build.py words   --user YOUR_KAGGLE_NAME      no GPU: where every word stands, for the judging page
python kaggle/build.py tune    --user YOUR_KAGGLE_NAME
"""
import argparse
import base64
import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PHOTOS = "surajitsadhukhan/indian-grocery-tax-invoice-image-dataset"


def pack(root=ROOT, go_on=()):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for pat in ("zse/*.py", "settings/*.json", "labels/*.jsonl"):
            for f in sorted(root.glob(pat)):
                z.write(f, f.relative_to(root).as_posix())
        for plan in go_on:  # only the names of the readings that are there already
            rows = [json.loads(x) for f in sorted((ROOT / "runs" / plan).glob("readings-*.jsonl")) for x in open(f, encoding="utf-8")]
            z.writestr(f"runs/{plan}/readings-earlier.jsonl", "".join(json.dumps({k: r[k] for k in ("id", "setting", "damage", "level")}) + "\n" for r in rows))
    return base64.b64encode(buf.getvalue()).decode()


SETUP = '''!pip install -q "transformers==4.57.6" "huggingface_hub<1.0" "peft==0.22.0" accelerate einops pytesseract pypdfium2 faiss-cpu
!which tesseract || (apt-get -qq update && apt-get -qq install -y tesseract-ocr)
import base64, glob, io, os, zipfile
os.makedirs("/kaggle/working", exist_ok=True)
%cd /kaggle/working
zipfile.ZipFile(io.BytesIO(base64.b64decode(open("/dev/null").read() or CODE))).extractall(".")
os.environ["HF_HOME"] = "/tmp/hf"
found = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/modeling_patram15.py", recursive=True)]
if found:
    os.environ["PATRAM"] = found[0]
else:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
print("weights:", os.environ.get("PATRAM", "from Hugging Face"))'''

WEIGHTS = '''from kaggle_secrets import UserSecretsClient
from huggingface_hub import snapshot_download
snapshot_download("bharatgenai/Patram1.5-7B", local_dir="/kaggle/working/patram", token=UserSecretsClient().get_secret("HF_TOKEN"))
!rm -rf /kaggle/working/patram/.cache
!du -sh /kaggle/working/patram'''


DATA = '''!pip install -q "huggingface_hub<1.0" pytesseract pypdfium2
!which tesseract || (apt-get -qq update && apt-get -qq install -y tesseract-ocr)
import base64, io, os, zipfile
%cd /kaggle/working
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall("/tmp/code")
os.environ["HF_HOME"] = "/tmp/hf"
%cd /tmp/code'''
FIND = '''import glob, os
os.environ["PAGES"] = os.path.dirname(sorted(glob.glob("/kaggle/input/**/pages/manifest.jsonl", recursive=True))[0])
!wc -l $PAGES/manifest.jsonl'''


def notebook(cells):
    out = []
    for i, c in enumerate(cells):
        kind = "markdown" if c.startswith("#md ") else "code"
        src = (c[4:] if kind == "markdown" else c).splitlines(True)
        cell = {"id": f"c{i}", "cell_type": kind, "metadata": {}, "source": src}
        out.append(cell if kind == "markdown" else {**cell, "execution_count": None, "outputs": []})
    return {"cells": out, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", help="weights, looks, data, words, tune, or the name of a file in settings, with :MINUTES and :SHARD behind it if it needs its own. SHARD can also be backwards, to begin with the last page")
    ap.add_argument("--user", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--minutes", type=int, default=660, help="stop cleanly before Kaggle's 12 hour limit")
    ap.add_argument("--then", nargs="*", default=[], help="plans to read after it in the same notebook, as long as there is time")
    ap.add_argument("--until", help="the plans in --then stop at this Indian time, for example 2026-12-28T06:00, so that the first plan's results do not have to wait for them")
    ap.add_argument("--at-least", type=int, default=0, help="minutes for the plans in --then even if the notebook had to wait until after --until")
    ap.add_argument("--go-on", action="store_true", help="leave out the readings that are in runs/ already")
    ap.add_argument("--code", type=Path, default=ROOT, help="folder to take the code from, for example the code of an earlier notebook, so that all readings are made by the same program")
    ap.add_argument("--adapter", help="slug of the notebook that did the tuning, for example zse-tune")
    ap.add_argument("--extra", default="", help="more options for the command")
    ap.add_argument("--name", help="another name for the notebook, for a second try beside the first")
    ap.add_argument("--pages", default="zse-pages", help="the notebook that made the pages")
    a = ap.parse_args()
    part = a.shard.replace("/", "of")
    plans = [(p.split(":") + ["", ""])[:3] for p in (a.job, *a.then)]
    a.job = plans[0][0]
    slug = (a.name or (a.pages if a.job == "data" else f"zse-{a.job}")) + ("" if a.shard == "0/1" else f"-{part}")
    gpu, photos = a.job not in ("weights", "looks", "data", "words"), a.job == "indian"
    if photos and not (ROOT / "labels/indian.jsonl").exists():
        raise SystemExit("label the bills first: python -m zse.label")
    if a.job == "weights":
        cells = ["#md Downloads Patram once. Needs the secret HF_TOKEN (Add-ons > Secrets) and Internet on. No GPU.", WEIGHTS]
    elif a.job == "looks":
        cells = ["#md What every picture looks like, to find repeats. No GPU, no secret.", f'CODE = "{pack()}"', DATA,
                 "!python -m zse.receiptbench looks --looks /kaggle/working/looks.jsonl", 'assert os.path.exists("/kaggle/working/looks.jsonl"), "the step above failed"']
    elif a.job == "words":
        cells = ["#md Where every word stands on the pages. No GPU, no secret.", f'CODE = "{pack()}"', DATA, FIND, "!python -m zse.witness --data $PAGES --out /kaggle/working/words.jsonl; ls -la /kaggle/working"]
    elif a.job == "data":
        if not (ROOT / "labels/receiptbench_split.jsonl").exists():
            raise SystemExit("decide the splits first: python -m zse.receiptbench split")
        out = "/kaggle/working"
        cells = ["#md Downloads the public sets and keeps only the pages that are needed. No GPU, no secret.", f'CODE = "{pack()}"', DATA]
        cells += [f"!python -m zse.data --out {out}/pages --sources receiptbench sroie cord vrdu --fit 0 --calibrate 0 --test 100 --train 3000 {a.extra}",
                  f"!rm -rf {out}/pages/raw; du -sh {out}/pages; ls -la {out}",
                  f'assert os.path.exists("{out}/pages/manifest.jsonl"), "a step above failed"']
    else:
        for p, _, _ in plans:
            if p != "tune" and not (ROOT / f"settings/{p}.json").exists():
                raise SystemExit(f"settings/{p}.json does not exist")
        data = FIND
        if photos:
            data = ("!python -m zse.data --out /tmp/pages --sources indian --photos \"$(dirname $(find /kaggle/input -name '*.jpg' -path '*hotos*' | head -1))\" --labels labels/indian.jsonl\n"
                    "%env PAGES=/tmp/pages")
        if a.job == "tune":
            work = f"!python -m zse.finetune --data $PAGES --out /kaggle/working/adapters/careful --max-crops 12 --steps 400 --minutes {a.minutes} {a.extra}"
        else:
            tuned = f" --adapter $(dirname $(find /kaggle/input -path '*{a.adapter}*last/adapter_config.json' | head -1))" if a.adapter else ""
            until = datetime.fromisoformat(a.until + "+05:30").timestamp() if a.until else "float(os.environ['STOP'])"
            work = [f'import time\nos.environ["STOP"] = str(time.time() + 60 * {a.minutes})\nos.environ["LATER"] = str(min(float(os.environ["STOP"]), max({until}, time.time() + 60 * {a.at_least})))']
            work += [f"!python -m zse.run settings/{p}.json --data $PAGES --out /kaggle/working/runs/{p} --shard {a.shard if own == 'backwards' else own or a.shard}{' --backwards' * (own == 'backwards')} --stop-at ${'LATER' if i or m else 'STOP'}{f' --minutes {m}' if m else ''}{tuned} {a.extra}" for i, (p, m, own) in enumerate(plans)]
        tail = "!cd /kaggle/working && rm -f runs/*/readings-earlier.jsonl; zip -qr results.zip runs adapters 2>/dev/null; rm -rf zse settings labels runs; ls -la"
        if a.job == "tune":
            tail = "!cd /kaggle/working && rm -rf zse settings labels; ls -R adapters | head -20"
        cells = [f"#md {', then '.join(p for p, _, _ in plans)}, shard {a.shard}", f'CODE = "{pack(a.code, [p for p, _, _ in plans] if a.go_on else [])}"', SETUP.replace('open("/dev/null").read() or ', ""), "!nvidia-smi -L", data, *([work] if isinstance(work, str) else work), tail]
    out = ROOT / "kaggle" / "out" / slug
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.ipynb").write_text(json.dumps(notebook(cells), indent=1))
    meta = {"id": f"{a.user}/{slug}", "title": slug, "code_file": "run.ipynb", "language": "python", "kernel_type": "notebook", "is_private": "true",
            "enable_gpu": str(gpu).lower(), "enable_internet": "true", "dataset_sources": [PHOTOS] if photos else [], "competition_sources": [],
            "kernel_sources": ([f"{a.user}/zse-weights", f"{a.user}/{a.pages}"] if gpu else [f"{a.user}/{a.pages}"] if a.job == "words" else []) + ([f"{a.user}/{a.adapter}"] if a.adapter else []), "model_sources": []}
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}\nnext: kaggle kernels push -p {out.relative_to(ROOT)}" + ("  --no-run, then open it on kaggle.com, add the HF_TOKEN secret and press Save Version > Save & Run All" if a.job == "weights" else ""))


if __name__ == "__main__":
    main()

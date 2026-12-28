"""LoRA tuning on real training pages, with pages whose value was erased or made unreadable mixed in.

Tuning only on clean answers teaches a model to always answer. The erased and ruined pages, whose right answer is null,
are there to keep the habit of saying "not there". Their share is one of the dials that tradeoff.py measures.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from PIL import Image

from . import damage, prompts
from .data import SCHEMAS, load

LANGUAGE = r".*language_model\.layers\.\d+\..*(qkv_proj|o_proj|up_gate_proj|down_proj)"
EVERYTHING = (r".*(language_model\.layers\.\d+\..*(qkv_proj|o_proj|up_gate_proj|down_proj)"
              r"|vision_tower\..*(q_proj|k_proj|v_proj|o_proj|fc1|fc2)|adapter\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj))")


def lesson(root, page, rng, blank_share):
    """One training example: picture, question and the JSON that should come back."""
    im, truth = Image.open(Path(root) / page["image"]).convert("RGB"), page["truth"]
    full = {k: (v[0] if v else None) for k, v in truth.items()}
    roll = rng.random()
    can = [k for k, b in page["boxes"].items() if b and truth.get(k)]
    if roll < blank_share and can:
        k = rng.choice(can)
        import numpy as np
        im, full[k] = Image.fromarray(damage.erase(np.array(im), page["boxes"][k])), None
    elif roll < blank_share + 0.25:
        kind = rng.choice(["blur", "photocopy", "dark", "jpeg", "tilt"])
        im = damage.apply(im, page, kind, rng.choice([1, 2]))[0]
    schema = {k: f for k, f in SCHEMAS[page["source"]].items() if k in full}
    names = list(schema)
    if rng.random() < 0.3:
        rng.shuffle(names)
    schema = {k: schema[k] for k in names}
    return im, prompts.read_a(schema), json.dumps({k: full[k] for k in names}, ensure_ascii=False)


def encode(proc, im, question, answer, max_crops, dev):
    tk = proc.tokenizer
    turn = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    head = tk.apply_chat_template(turn, tokenize=False, add_generation_prompt=True)
    x = dict(proc(text=head, images=[im], return_tensors="pt", max_crops=max_crops))
    tail = torch.tensor([tk(answer + "<|im_end|>", add_special_tokens=False)["input_ids"]])
    n = x["input_ids"].shape[1]
    x["input_ids"] = torch.cat([x["input_ids"], tail], 1)
    x["attention_mask"] = torch.ones_like(x["input_ids"])
    x["token_type_ids"] = torch.cat([x["token_type_ids"], torch.zeros_like(tail)], 1)
    x["labels"] = x["input_ids"].clone()
    x["labels"][:, :n] = -100
    return {k: v.to(dev) for k, v in x.items()}


def tune(model, proc, rows, root, out, steps=600, lr=5e-5, rank=16, blank_share=0.25, max_crops=24, accumulate=4, vision=False,
         seed=0, held=24, minutes=0, save_every=200):
    from peft import LoraConfig, get_peft_model
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    half = next(model.parameters()).dtype == torch.float16
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.05, target_modules=EVERYTHING if vision else LANGUAGE))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    ours = [p for p in model.parameters() if p.requires_grad]
    for p in ours:
        p.data = p.data.float()
    print(f"{sum(p.numel() for p in ours) / 1e6:.1f}M trainable numbers, {len(rows)} training pages", flush=True)
    opt = torch.optim.AdamW(ours, lr, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s / steps, 1))))
    cuda = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=half and cuda)
    dev = model.get_base_model().get_input_embeddings().weight.device
    auto = lambda: torch.autocast("cuda" if cuda else "cpu", dtype=torch.float16 if half else torch.bfloat16, enabled=cuda)
    rng = random.Random(seed)
    rows = rows[:]
    rng.shuffle(rows)
    check, rows = rows[:held], rows[held:]
    fixed = [lesson(root, p, random.Random(i), blank_share) for i, p in enumerate(check)]
    log, t0, run = open(out / "log.jsonl", "a"), time.time(), []

    def validate():
        model.eval()
        with torch.no_grad(), auto():
            v = [model(**encode(proc, *f, max_crops, dev)).loss.item() for f in fixed]
        model.train()
        return sum(v) / max(len(v), 1)

    model.train()
    first = validate()
    print(f"held-out loss before tuning {first:.4f}", flush=True)
    for step in range(steps):
        for _ in range(accumulate):
            page = rows[rng.randrange(len(rows))]
            with auto():
                loss = model(**encode(proc, *lesson(root, page, rng, blank_share), max_crops, dev)).loss / accumulate
            scaler.scale(loss).backward()
            run.append(loss.item() * accumulate)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(ours, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        plan.step()
        late = minutes and time.time() - t0 > minutes * 60
        if (step + 1) % 20 == 0 or step + 1 in (1, 5, steps) or late:
            each = (time.time() - t0) / (step + 1)
            rec = {"step": step + 1, "loss": round(sum(run) / len(run), 4), "seconds_a_step": round(each, 2)}
            if (step + 1) % save_every == 0 or step + 1 == steps or late:
                rec["held_out"] = round(validate(), 4)
                model.save_pretrained(out / f"step-{step + 1}")
            run = []
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, f"about {each * (steps - step - 1) / 60:.0f} min left", flush=True)
        if late:
            print("time is up")
            break
    model.save_pretrained(out / "last")
    (out / "about.json").write_text(json.dumps({"steps": step + 1, "lr": lr, "rank": rank, "blank_share": blank_share, "vision": vision,
                                                "accumulate": accumulate, "pages": len(rows), "held_out_before": first}, indent=1))
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="adapters/careful")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--blank-share", type=float, default=0.25)
    ap.add_argument("--max-crops", type=int, default=24)
    ap.add_argument("--accumulate", type=int, default=4)
    ap.add_argument("--vision", action="store_true", help="tune the picture side too, needs a 48 GB card")
    ap.add_argument("--minutes", type=float, default=0)
    a = ap.parse_args()
    rows = [r for r in load(a.data) if r["split"] == "train"]
    if not rows:
        raise SystemExit("No training pages. Build them with: python -m zse.data --train 300")
    assert not {r["sha"] for r in rows} & {r["sha"] for r in load(a.data) if r["split"] != "train"}
    from .reader import Reader
    r = Reader.load()
    tune(r.model, r.proc, rows, a.data, a.out, a.steps, a.lr, a.rank, a.blank_share, a.max_crops, a.accumulate, a.vision, minutes=a.minutes)


if __name__ == "__main__":
    main()

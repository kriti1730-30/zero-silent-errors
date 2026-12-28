"""Patram 1.5 with everything the trust model needs: token probabilities, runner-up margins and hidden states.

The picture is by far the most expensive part of a question, so it is read once per page and every question about
that page starts from the same cached prefix.

On two cards each holds half of the model and waits while the other one works. Two threads ("hands"), each with a page of
its own, keep both busy.
"""
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer

MODEL_ID = os.environ.get("PATRAM", "bharatgenai/Patram1.5-7B")


def read_ahead(folder, piece=1 << 30, hands=12):
    """Reads the weights once, in large pieces side by side. Over a network disk the small pieces that the library asks for take many minutes."""
    def through(job):
        path, at = job
        with open(path, "rb", buffering=0) as f:
            f.seek(at)
            while f.tell() < at + piece and f.read(1 << 24):
                pass
    jobs = [(p, at) for p in sorted(Path(folder).glob("*.safetensors")) for at in range(0, p.stat().st_size, piece)]
    with ThreadPoolExecutor(hands) as pool:
        list(pool.map(through, jobs))


class Roomy(DynamicLayer):
    """Room for the whole answer is set aside at the start. The library's own memory copies the complete page again for every new token."""

    def __init__(self, k, v, n, more):
        super().__init__()
        self.lazy_initialization(k)
        self.whole = [x.new_empty((n, x.shape[1], x.shape[2] + more, x.shape[3])) for x in (k, v)]
        for w, x in zip(self.whole, (k, v)):
            w[:, :, :x.shape[2]] = x
        self.upto(k.shape[2])

    def upto(self, m):
        self.keys, self.values = (w[:, :, :m] for w in self.whole)
        return self.keys, self.values

    def update(self, key_states, value_states, cache_kwargs=None):
        a = self.keys.shape[2]
        b = a + key_states.shape[2]
        self.whole[0][:, :, a:b], self.whole[1][:, :, a:b] = key_states, value_states
        return self.upto(b)


@dataclass
class Page:
    cache: list
    length: int
    feature: list
    tokens: int


@dataclass
class Answer:
    text: str
    ids: list
    logp: list
    margin: list
    ends: list
    hidden: object = None
    cut: bool = False


@dataclass
class Reader:
    model: object = None
    proc: object = None
    layers: tuple = (16, 24)
    max_crops: int = 24
    hands: int = 1  # how many threads use this reader at the same time
    seen: dict = field(default_factory=dict)
    lock: object = field(default_factory=threading.RLock)  # a tokenizer must not be used by two threads at once

    @classmethod
    def load(cls, adapter=None, **kw):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        tok = os.environ.get("HF_TOKEN")
        gb = [torch.cuda.get_device_properties(i).total_memory / 2**30 for i in range(torch.cuda.device_count())]
        if not gb:
            raise SystemExit("No GPU found.")
        t4 = not torch.cuda.is_bf16_supported(including_emulation=False)
        place = "auto" if gb[0] < 20 else "cuda:0"
        read_ahead(MODEL_ID)
        proc = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True, token=tok)
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, trust_remote_code=True, token=tok, device_map=place, torch_dtype=torch.float16 if t4 else torch.bfloat16)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
        return cls(model.eval(), proc, **kw)

    def machine(self):
        import transformers
        many = range(torch.cuda.device_count())
        return {"cards": [torch.cuda.get_device_name(i) for i in many], "GB used": [round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in many],
                "numbers": str(next(self.model.parameters()).dtype), "attention": getattr(self.core().config, "_attn_implementation", "?"),
                "torch": torch.__version__, "transformers": transformers.__version__}

    def core(self):
        m = self.model
        return m.get_base_model() if hasattr(m, "get_base_model") else m

    def dial(self, s):
        """LoRA strength: 0 is the released model, 1 is the tuned one, anything between is a blend."""
        for m in self.model.modules():
            if hasattr(m, "scaling") and isinstance(m.scaling, dict):
                for k in m.scaling:
                    m.scaling[k] = s * m.lora_alpha[k] / m.r[k]

    def tail(self, prompt):
        with self.lock:
            text = self.proc.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            return self.proc.tokenizer(text, add_special_tokens=False)["input_ids"]

    @torch.inference_mode()
    def open(self, image, max_crops=None):
        with self.lock:
            x = self.proc(text="<|image|>", images=[image], return_tensors="pt", max_crops=max_crops or self.max_crops)
        dev = self.core().get_input_embeddings().weight.device
        x = {k: v.to(dev) for k, v in dict(x).items() if hasattr(v, "to")}
        for last in (False, True):
            try:
                out = self.core()(**x, use_cache=True, logits_to_keep=1)
                break
            except torch.cuda.OutOfMemoryError:
                if last:
                    raise
            torch.cuda.empty_cache()
            time.sleep(5)  # the other hand gives its memory back when its page is done
        feat = out.image_hidden_states.float().mean(0)
        kv = [(l.keys, l.values) for l in out.past_key_values.layers]
        n = x["input_ids"].shape[1]
        return Page(kv, n, feat.cpu().tolist(), n)

    def room(self, page, n, extra):
        """How many questions fit in memory side by side for this page."""
        if not torch.cuda.is_available():
            return n
        need = {}
        for k, v in page.cache:
            need[k.device] = need.get(k.device, 0) + 2 * k[0].numel() * k.element_size() * (page.length + extra) / page.length
        free = lambda d: torch.cuda.mem_get_info(d)[0] + torch.cuda.memory_reserved(d) - torch.cuda.memory_allocated(d)
        return max(1, min([n] + [int((free(d) * 0.8 / self.hands - 6e8) / b) for d, b in need.items()]))

    def in_parts(self, tails, step, work):
        """work(tails, how many went before) in batches that fit in memory. Smaller ones if the guess was too bold."""
        out, i = [], 0
        while i < len(tails):
            try:
                out += work(tails[i:i + step], i)
                i += step
                continue
            except torch.cuda.OutOfMemoryError:
                if step == 1:
                    raise
            torch.cuda.empty_cache()
            step = max(1, step // 2)
        return out

    @torch.inference_mode()
    def ask(self, page, prompts, max_new=256, temperature=0.0, hidden=False, seed=0):
        tails = [self.tail(p) for p in prompts]
        return self.in_parts(tails, self.room(page, len(tails), max(map(len, tails)) + max_new),
                             lambda some, i: self._ask(page, some, max_new, temperature, hidden, seed + i))

    def _start(self, page, tails, more=0):
        """A batch of questions laid out behind the cached picture. Short ones are padded between the picture and the text."""
        dev = self.core().get_input_embeddings().weight.device
        n, width, base = len(tails), max(map(len, tails)), page.length
        cache = DynamicCache()
        cache.layers = [Roomy(k, v, n, width + more) for k, v in page.cache]
        ids = torch.full((n, width), self.proc.tokenizer.pad_token_id, device=dev)
        mask = torch.zeros((n, base + width), dtype=torch.long, device=dev)
        pos = torch.zeros((n, width), dtype=torch.long, device=dev)
        mask[:, :base] = 1
        for i, t in enumerate(tails):
            ids[i, width - len(t):] = torch.tensor(t, device=dev)
            mask[i, base + width - len(t):] = 1
            pos[i, width - len(t):] = torch.arange(base, base + len(t), device=dev)
        return cache, ids, mask, pos

    def _step(self, cache, ids, mask, pos, at):
        here = torch.arange(at, at + ids.shape[1], device=ids.device)
        out = self.core()(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True,
                          cache_position=here, logits_to_keep=1)
        return torch.log_softmax(out.logits[:, -1].float().to(ids.device), -1)

    def _ask(self, page, tails, max_new, temperature, hidden, seed):
        core, tk = self.core(), self.proc.tokenizer
        cache, ids, mask, pos = self._start(page, tails, max_new)
        n, dev = len(tails), ids.device
        stop = core.generation_config.eos_token_id
        stop = torch.tensor(stop if isinstance(stop, list) else [stop], device=dev)
        grabbed, hooks = {}, []
        if hidden:
            stack, me = core.model.language_model.layers, threading.get_ident()

            def keep(li):
                def hook(m, a, o):
                    if threading.get_ident() == me:  # the other hand's page passes through the same layer
                        grabbed.setdefault(li, []).append((o[0] if isinstance(o, tuple) else o)[:, -1].detach().half())
                return hook
            hooks = [stack[li].register_forward_hook(keep(li)) for li in self.layers]
        rng = torch.Generator(dev).manual_seed(seed) if temperature else None
        toks, lps, mgs = [], [], []
        done, at = torch.zeros(n, dtype=torch.bool, device=dev), page.length
        try:
            for step in range(max_new):
                lp = self._step(cache, ids, mask, pos, at)
                at += ids.shape[1]
                top = lp.topk(2, -1).values
                if temperature:
                    nxt = torch.multinomial(torch.softmax(lp / temperature, -1), 1, generator=rng)[:, 0]
                else:
                    nxt = lp.argmax(-1)
                toks.append(nxt.masked_fill(done, -1))
                lps.append(lp.gather(1, nxt[:, None])[:, 0])
                mgs.append(top[:, 0] - top[:, 1])
                done |= torch.isin(nxt, stop)
                if done.all():
                    break
                ids = nxt.masked_fill(done, tk.pad_token_id)[:, None]
                mask = torch.cat([mask, torch.ones((n, 1), dtype=torch.long, device=dev)], 1)
                pos = pos[:, -1:] + 1
        finally:
            for h in hooks:
                h.remove()
        toks, lps, mgs = (torch.stack(t, 1).cpu() for t in (toks, lps, mgs))
        hid = torch.stack([torch.stack(grabbed[li], 1).cpu() for li in self.layers], 2) if hidden else None
        res, stops = [], set(stop.tolist())
        for i in range(n):
            row = toks[i].tolist()
            m = next((j for j, t in enumerate(row) if t in stops or t < 0), len(row))
            row = row[:m]
            ends = [len(tk.decode(row[:j + 1], skip_special_tokens=True, clean_up_tokenization_spaces=False)) for j in range(m)]
            res.append(Answer(tk.decode(row, skip_special_tokens=True, clean_up_tokenization_spaces=False), row, lps[i, :m].tolist(),
                              mgs[i, :m].tolist(), ends, hid[i, :m] if hidden else None, m == toks.shape[1] and m == max_new))
        return res

    @torch.inference_mode()
    def yes(self, page, prompts):
        """Probability that the answer to each question starts with yes rather than no."""
        tk = self.proc.tokenizer
        with self.lock:
            if "yes" not in self.seen:
                first = lambda words: sorted({tk(w, add_special_tokens=False)["input_ids"][0] for w in words})
                self.seen["yes"] = first(["Yes", "yes", " Yes", " yes"]), first(["No", "no", " No", " no"])
        y, n = self.seen["yes"]
        tails = [self.tail(p) for p in prompts]

        def work(some, _):
            lp = self._step(*self._start(page, some), page.length)
            return torch.sigmoid(torch.logsumexp(lp[:, y], 1) - torch.logsumexp(lp[:, n], 1)).tolist()
        return self.in_parts(tails, self.room(page, len(tails), max(map(len, tails)) + 1), work)

"""How much a page looks like the pages the cut-off was set on.

Two views of the same question. A small variational autoencoder learns to redraw patches of ordinary pages and does it badly on
patches it has never seen the like of. And Patram's own picture features (saved by run.py) give a distance to the known pages.
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from . import damage
from .data import load

SIDE = 64


class VAE(nn.Module):
    def __init__(self, z=32):
        super().__init__()
        c = [1, 24, 48, 64, 64]
        self.down = nn.Sequential(*[m for i in range(4) for m in (nn.Conv2d(c[i], c[i + 1], 4, 2, 1), nn.GroupNorm(8, c[i + 1]), nn.SiLU())])
        self.mu, self.lv, self.start = nn.Linear(1024, z), nn.Linear(1024, z), nn.Linear(z, 1024)
        c = c[::-1]
        self.up = nn.Sequential(*[m for i in range(4) for m in (nn.ConvTranspose2d(c[i], c[i + 1], 4, 2, 1),) + ((nn.GroupNorm(8, c[i + 1]), nn.SiLU()) if i < 3 else ())])

    def forward(self, x, draw=True):
        h = self.down(x).flatten(1)
        mu, lv = self.mu(h), self.lv(h).clamp(-8, 6)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp() if draw else mu
        return self.up(self.start(z).view(-1, 64, 4, 4)), mu, lv

    def cost(self, x, draw=True):
        y, mu, lv = self(x, draw)
        return F.mse_loss(y, x, reduction="none").sum((1, 2, 3)), 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(1)


def patches(im, n=24, seed=0):
    """Patches with print on them, taken at one common scale."""
    g = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY)
    s = 900 / g.shape[1]
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    if g.shape[0] < SIDE + 1:
        g = cv2.copyMakeBorder(g, 0, SIDE + 1 - g.shape[0], 0, 0, cv2.BORDER_REPLICATE)
    rng, got = random.Random(seed), []
    for _ in range(n * 4):
        y, x = rng.randrange(g.shape[0] - SIDE), rng.randrange(g.shape[1] - SIDE)
        got.append(g[y:y + SIDE, x:x + SIDE])
    got.sort(key=lambda p: -p.std())
    return np.stack(got[:n]).astype(np.float32)[:, None] / 127.5 - 1


def train(sets, epochs=12, lr=2e-3, beta=1.0, seed=0, dev=None):
    torch.manual_seed(seed)
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    x, m = torch.from_numpy(np.concatenate(sets)), VAE().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr)
    steps = epochs * (len(x) // 128 + 1)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    for e in range(epochs):
        order, tot = torch.randperm(len(x)), 0.0
        for i in range(0, len(x), 128):
            b = x[order[i:i + 128]].to(dev)
            rec, kl = m.cost(b)
            loss = (rec + beta * kl).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            plan.step()
            tot += loss.item() * len(b)
        if e in (0, epochs // 2, epochs - 1):
            print(f"  epoch {e + 1}: {tot / len(x):.1f}", flush=True)
    return m.eval()


@torch.inference_mode()
def strangeness(m, p):
    """Redrawing cost against how much there is to draw, so that a busy page is not strange just for being busy."""
    x = torch.from_numpy(p).to(next(m.parameters()).device)
    rec, kl = m.cost(x, draw=False)
    return float((rec / (x.var((1, 2, 3)) * SIDE * SIDE + 8)).mean()), float(kl.mean())


class Distance:
    """Distance to the known pages in a feature space, with a shrunken covariance."""

    def fit(self, x, dims=40):
        from sklearn.covariance import LedoitWolf
        from sklearn.decomposition import PCA
        x = np.asarray(x, float)
        self.pca = PCA(min(dims, len(x) // 3, x.shape[1])).fit(x)
        self.cov = LedoitWolf().fit(self.pca.transform(x))
        return self

    def score(self, x):
        return self.cov.mahalanobis(self.pca.transform(np.asarray(x, float)))


def auc(low, high):
    """Chance that a strange page scores above a familiar one."""
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score([0] * len(low) + [1] * len(high), list(low) + list(high)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--known", nargs="+", default=["sroie", "cord"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--pages", type=int, default=60, help="pages per test")
    ap.add_argument("--kinds", nargs="*", default=["blur", "lowres", "photocopy", "dark", "jpeg"])
    ap.add_argument("--out", default="results/familiar.json")
    a = ap.parse_args()
    rows, root = load(a.data), Path(a.data)
    opened = lambda r: Image.open(root / r["image"]).convert("RGB")
    known = [r for r in rows if r["source"] in a.known and r["split"] in ("fit", "calibrate", "train")]
    print(f"training on {len(known)} pages from {', '.join(a.known)}")
    model = train([patches(opened(r), seed=i) for i, r in enumerate(known)], a.epochs)
    fresh = [r for r in rows if r["source"] in a.known and r["split"] == "test"]
    random.Random(1).shuffle(fresh)
    fresh = fresh[:a.pages]
    base = [strangeness(model, patches(opened(r))) for r in fresh]
    sharp = lambda im: -float(np.log1p(cv2.Laplacian(cv2.cvtColor(np.array(im.resize((900, max(int(im.height * 900 / im.width), 1)))), cv2.COLOR_RGB2GRAY), cv2.CV_32F).var()))
    base_sharp = [sharp(opened(r)) for r in fresh]
    out = []
    print(f"\n{'pages compared with ordinary ones':<36}{'autoencoder':>12}{'its latent':>12}{'sharpness alone':>17}")

    def row(name, ims):
        s = [strangeness(model, patches(im)) for im in ims]
        r = {"test": name, "vae": auc([b[0] for b in base], [x[0] for x in s]), "kl": auc([b[1] for b in base], [x[1] for x in s]),
             "sharpness": auc(base_sharp, [sharp(im) for im in ims])}
        out.append(r)
        print(f"{name:<36}{r['vae']:>12.2f}{r['kl']:>12.2f}{r['sharpness']:>17.2f}", flush=True)

    for kind in a.kinds:
        for level in (1, 2, 4):
            row(f"{kind}, level {level}", [damage.apply(opened(r), r, kind, level)[0] for r in fresh])
    for src in sorted({r["source"] for r in rows} - set(a.known)):
        some = [r for r in rows if r["source"] == src][:a.pages]
        row(f"never seen source: {src}", [opened(r) for r in some])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    torch.save(model.state_dict(), Path(a.out).with_suffix(".pt"))


if __name__ == "__main__":
    main()

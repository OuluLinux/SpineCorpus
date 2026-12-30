"""Tiny character-level transformer (pure numpy) for the SpineCorpus demos.

Decoder-only LM: token + learned-position embeddings, pre-LN blocks with
causal multi-head attention and a ReLU MLP, untied output head. Analytic
backward mirrors the forward operation-by-operation; verify with the
finite-difference gradcheck in run_demo.py before trusting any training run.
"""

import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools"))


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------- data

def load_pairs(slice_name="psych"):
    import spine
    items = spine.load_items(slice_name)
    eng = {}
    with open(os.path.join(spine.slice_dir(slice_name), "english.txt"),
              encoding="utf-8") as fh:
        for line in fh:
            iid, _, text = line.rstrip("\n").partition("\t")
            eng[iid] = text
    return {it["id"]: (eng[it["id"]], it["dense"]) for it in items}


MARK_E = "<<E>>"
MARK_D = "<<D>>"


def episode(english, dense):
    return f"{MARK_E}\n{english}\n{MARK_D}\n{dense}\n"


class CharVocab:
    UNK = 0

    def __init__(self, texts):
        chars = sorted({c for t in texts for c in t})
        self.itoc = [CharVocab.UNK] + chars       # index 0 reserved (UNK fallback)
        self.ctoi = {c: i for i, c in enumerate(self.itoc)}

    def __len__(self):
        return len(self.itoc)

    def encode(self, s):
        return np.array([self.ctoi.get(c, CharVocab.UNK) for c in s], dtype=np.int64)

    def decode_id(self, i):
        return self.itoc[int(i)]


# ------------------------------------------------------------- LN + loss ----

def ln_fwd(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    xs = (x - mu) * rstd
    return xs * g + b, xs, rstd


def ln_bwd(dout, xs, rstd, g):
    """Returns (dx, dg, db) for y = LN(x)*g + b. Reduction over leading axes."""
    dxs = dout * g
    red = tuple(range(dout.ndim - 1))
    dg = (dout * xs).sum(axis=red)
    db = dout.sum(axis=red)
    m1 = dxs.mean(-1, keepdims=True)
    m2 = (dxs * xs).mean(-1, keepdims=True)
    dx = rstd * (dxs - m1 - xs * m2)
    return dx, dg, db


def softmax_ce_grad(logits, targets):
    """Mean cross-entropy; logits/targets share shape (..., V)/(...). Returns
    (loss_float, dlogits_same_shape_as_logits)."""
    shp = logits.shape
    V = shp[-1]
    flat_l = logits.reshape(-1, V)
    flat_y = targets.reshape(-1)
    n = flat_l.shape[0]
    m = flat_l.max(-1, keepdims=True)
    logp = (flat_l - m) - np.log(np.exp(flat_l - m).sum(-1, keepdims=True))
    nll = float(-logp[np.arange(n), flat_y].mean())
    probs = np.exp(logp)
    probs[np.arange(n), flat_y] -= 1.0
    return nll, (probs / n).reshape(shp)


# ------------------------------------------------------------------ model ---

class TinyTransformer:
    def __init__(self, vocab_size, d=64, heads=2, layers=2, ff=128, pos_max=512,
                 seed=0, dtype=np.float32):
        rng = np.random.default_rng(seed)
        s = 0.02
        self.V, self.d, self.H, self.nl = vocab_size, d, heads, layers
        self.ff = ff
        self.hd = d // heads
        self.scale = 1.0 / math.sqrt(self.hd)
        self.pos_max = pos_max
        self.dtype = dtype
        P = {}
        P["E"] = rng.normal(0, s, (vocab_size, d))
        P["pos"] = rng.normal(0, s, (pos_max, d))
        for l in range(layers):
            p = f"L{l}."
            P[p + "g1"] = np.ones(d); P[p + "b1"] = np.zeros(d)
            P[p + "qkv"] = rng.normal(0, s, (d, 3 * d))
            P[p + "o"] = rng.normal(0, s, (d, d))
            P[p + "g2"] = np.ones(d); P[p + "b2"] = np.zeros(d)
            P[p + "f1"] = rng.normal(0, s, (d, ff)); P[p + "fb1"] = np.zeros(ff)
            P[p + "f2"] = rng.normal(0, s, (ff, d)); P[p + "fb2"] = np.zeros(d)
        P["U"] = rng.normal(0, s, (vocab_size, d))
        self.P = {k: np.asarray(v, dtype=dtype) for k, v in P.items()}

    def n_params(self):
        return sum(v.size for v in self.P.values())

    # ----------------------------------------------------------- forward

    def forward(self, ids, want_cache=False):
        """ids: (B,T) int64 -> logits (B,T,V). Cache activations when asked
        (training/backward path only). Final LN uses fixed g=1,b=0, so its
        normalized output equals the activation used by the head."""
        B, T = ids.shape
        dt = self.dtype
        d = self.d
        c = {"ids": ids, "T": T}
        x = self.P["E"][ids] + self.P["pos"][:T][None, :, :]
        mask = np.triu(np.full((T, T), -1e9), 1)[None, None].astype(dt)
        ones = np.ones(d, dtype=dt)
        zeros = np.zeros(d, dtype=dt)
        for l in range(self.nl):
            p = f"L{l}."
            h, xs1, rstd1 = ln_fwd(x, self.P[p + "g1"], self.P[p + "b1"])
            h1 = h.reshape(B * T, d)
            qkv = (h1 @ self.P[p + "qkv"]).reshape(B, T, 3, self.H, self.hd)
            q = qkv[:, :, 0].transpose(0, 2, 1, 3)   # (B,H,T,hd)
            k = qkv[:, :, 1].transpose(0, 2, 1, 3)
            v = qkv[:, :, 2].transpose(0, 2, 1, 3)
            # batched matmul instead of einsum: same math, but this box's
            # numpy einsum misses the BLAS path (~6x slower on these shapes)
            scores = (q @ np.swapaxes(k, -1, -2)) * self.scale + mask
            scores -= scores.max(-1, keepdims=True)
            att = np.exp(scores)
            att /= att.sum(-1, keepdims=True)
            ctx = att @ v                                       # (B,H,T,hd)
            ctx2 = ctx.transpose(0, 2, 1, 3).reshape(B * T, d)
            a = (ctx2 @ self.P[p + "o"]).reshape(B, T, d)
            x1 = x + a
            h2b, xs2, rstd2 = ln_fwd(x1, self.P[p + "g2"], self.P[p + "b2"])
            h2d = h2b.reshape(B * T, d)
            flin = h2d @ self.P[p + "f1"] + self.P[p + "fb1"]
            fpost = np.maximum(flin, 0)
            x = x1 + (fpost @ self.P[p + "f2"] + self.P[p + "fb2"]).reshape(B, T, d)
            if want_cache:
                c[l] = dict(xs1=xs1, rstd1=rstd1, h1=h1, q=q, k=k, v=v, att=att,
                            ctx2=ctx2, xs2=xs2, rstd2=rstd2, h2=h2d,
                            pre=(flin > 0), fpost=fpost)
        yf, xsf, rstdf = ln_fwd(x, ones, zeros)   # yf == xsf (g=1, b=0)
        logits = (xsf.reshape(B * T, d) @ self.P["U"].T).reshape(B, T, self.V)
        if want_cache:
            c["xsf"] = xsf
            c["rstdf"] = rstdf
            return logits, c
        return logits

    # ----------------------------------------------------------- backward

    def backward(self, c, dlogits):
        """dlogits: (B,T,V) upstream gradient of a scalar loss wrt logits.
        Returns dict of parameter gradients keyed like self.P."""
        B, T = c["ids"].shape
        dt = self.dtype
        d = self.d
        dl = np.asarray(dlogits, dtype=dt).reshape(B * T, self.V)
        G = {kk: np.zeros_like(vv) for kk, vv in self.P.items()}

        # head: logits = xsf @ U.T
        xsf = c["xsf"]
        G["U"] += dl.T @ xsf.reshape(B * T, d)
        dout = (dl @ self.P["U"]).reshape(B, T, d)
        dx, _, _ = ln_bwd(dout, xsf, c["rstdf"], np.ones(d, dtype=dt))

        for l in reversed(range(self.nl)):
            p = f"L{l}."
            cc = c[l]
            # dx currently = gradient wrt x2 (= x1 + f2, layer output)
            dx2 = dx.reshape(B * T, d)
            G[p + "f2"] += cc["fpost"].T @ dx2
            G[p + "fb2"] += dx2.sum(0)
            dfpost = dx2 @ self.P[p + "f2"].T
            dpre = dfpost * cc["pre"]                    # bool mask acts as 0/1
            G[p + "f1"] += cc["h2"].T @ dpre
            G[p + "fb1"] += dpre.sum(0)
            dh2 = (dpre @ self.P[p + "f1"].T).reshape(B, T, d)
            dx_x1, dg2, db2 = ln_bwd(dh2, cc["xs2"], cc["rstd2"], self.P[p + "g2"])
            G[p + "g2"] += dg2
            G[p + "b2"] += db2
            # residual x2 = x1 + f2: identity part 'dx' flows straight to x1
            dx1 = dx + dx_x1
            da = dx1.reshape(B * T, d)
            # attention branch a = ctx2 @ o
            G[p + "o"] += cc["ctx2"].T @ da
            dctx2 = da @ self.P[p + "o"].T
            dctx = dctx2.reshape(B, T, self.H, self.hd).transpose(0, 2, 1, 3)
            q, k, v, att = cc["q"], cc["k"], cc["v"], cc["att"]
            datt = dctx @ np.swapaxes(v, -1, -2)
            dv = np.swapaxes(att, -1, -2) @ dctx
            dS = att * (datt - (datt * att).sum(-1, keepdims=True)) * self.scale
            dq = dS @ k
            dk = np.swapaxes(dS, -1, -2) @ q
            dqkv = np.stack([dq.transpose(0, 2, 1, 3),
                             dk.transpose(0, 2, 1, 3),
                             dv.transpose(0, 2, 1, 3)], axis=2).reshape(B * T, 3 * d)
            G[p + "qkv"] += cc["h1"].T @ dqkv
            dh1 = (dqkv @ self.P[p + "qkv"].T).reshape(B, T, d)
            dx_att, dg1, db1 = ln_bwd(dh1, cc["xs1"], cc["rstd1"], self.P[p + "g1"])
            G[p + "g1"] += dg1
            G[p + "b1"] += db1
            # residual x1 = xin + a: identity term dx1 flows straight through,
            # plus the gradient arriving via LN1 -> qkv -> attention
            dx = dx1 + dx_att

        c["_dx_end"] = dx  # debug hook: grad wrt x0 (= E[ids] + pos[:T])
        dx0 = dx.reshape(B * T, d)
        np.add.at(G["E"], c["ids"].reshape(-1), dx0)
        G["pos"][:T] += dx.reshape(B, T, d).sum(0)   # sum over batch only
        return G

    # ---------------------------------------------------------- save/load

    def save(self, path):
        blob = dict(self.P)
        blob["__cfg__"] = np.array([self.V, self.d, self.H, self.nl, self.ff,
                                    self.pos_max], dtype=np.int64)
        np.savez(path, **blob)

    @staticmethod
    def load(path, vocab_size, dtype=np.float32):
        z = np.load(path)
        if "__cfg__" not in z.files:
            raise SystemExit(f"{path}: missing __cfg__ (not a SpineCorpus model)")
        cfg = z["__cfg__"]
        m = TinyTransformer.__new__(TinyTransformer)
        m.V, m.d, m.H, m.nl = (int(cfg[0]), int(cfg[1]), int(cfg[2]), int(cfg[3]))
        m.ff, m.pos_max = int(cfg[4]), int(cfg[5])
        m.hd = m.d // m.H
        m.scale = 1.0 / math.sqrt(m.hd)
        m.dtype = dtype
        m.P = {k: np.asarray(z[k], dtype=dtype) for k in z.files if k != "__cfg__"}
        if m.V != vocab_size:
            raise SystemExit("model.npz vocab size != current corpus vocab; "
                             "retrain (corpus changed since last training)")
        return m


# ------------------------------------------------------- optimizer/schedule --

def adam_step(P, G, state, lr, t, beta1=0.9, beta2=0.999, eps=1e-8, clip=1.0):
    if clip:
        gn = math.sqrt(sum(float((g.astype(np.float64) ** 2).sum())
                           for g in G.values()))
        if gn > clip:
            sc = clip / (gn + 1e-12)
            for k in G:
                G[k] = (G[k] * sc).astype(G[k].dtype)
    for k, g in G.items():
        st = state.setdefault(k, [np.zeros(P[k].shape), np.zeros(P[k].shape)])
        m, v = st
        g64 = g.astype(np.float64)
        m *= beta1
        m += (1 - beta1) * g64
        v *= beta2
        v += (1 - beta2) * (g64 * g64)
        mh = m / (1 - beta1 ** t)
        vh = v / (1 - beta2 ** t)
        P[k] = (P[k].astype(np.float64) - lr * mh / (np.sqrt(vh) + eps)).astype(P[k].dtype)


def lr_at(step, total, peak, warmup, floor_factor=0.05):
    if step < warmup:
        return peak * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    floor = peak * floor_factor
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * min(1.0, prog)))


def make_windows(stream_ids, winlen):
    n = len(stream_ids) // winlen
    if n == 0:
        raise SystemExit(f"stream shorter than window ({len(stream_ids)} < {winlen})")
    return np.stack([stream_ids[i * winlen:(i + 1) * winlen] for i in range(n)])
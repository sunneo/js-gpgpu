"""每個運算的反向梯度期望值（PyTorch autograd 產生）。用法：python tools/gen_nn_bwd_fixture.py > tools/nn_bwd_fixture.json

每個運算：輸入、上游梯度 dy、torch 算出的輸入梯度（與權重梯度）。JS 的反向核心要與這些逐元素一致。
"""
import json
import sys

import torch
import torch.nn.functional as F

torch.manual_seed(1)
out = {"generator": "torch %s autograd" % torch.__version__}


def flat(t):
    return t.detach().reshape(-1).double().tolist()


def grads(fn, inputs, dy):
    xs = [t.clone().requires_grad_(True) for t in inputs]
    y = fn(*xs)
    g = torch.autograd.grad(y, xs, grad_outputs=dy)
    return [flat(t) for t in g]


# linear：y = x Wᵀ + b（x: R×Din，W: Dout×Din）
R, Din, Dout = 5, 6, 4
x = torch.randn(R, Din)
W = torch.randn(Dout, Din)
b = torch.randn(Dout)
dy = torch.randn(R, Dout)
dx, dW, db = grads(lambda x_, W_, b_: F.linear(x_, W_, b_), [x, W, b], dy)
out["linear"] = {"R": R, "Din": Din, "Dout": Dout, "x": flat(x), "W": flat(W), "b": flat(b), "dy": flat(dy),
                 "dx": dx, "dW": dW, "db": db}

# silu：y = x·σ(x)
x = torch.randn(40) * 2
dy = torch.randn(40)
(dx,) = grads(lambda x_: F.silu(x_), [x], dy)
out["silu"] = {"x": flat(x), "dy": flat(dy), "dx": dx}

# 無仿射 LayerNorm（有偏變異數，eps 1e-6）
T, D = 5, 8
x = torch.randn(T, D) * 2 + 0.3
dy = torch.randn(T, D)
(dx,) = grads(lambda x_: F.layer_norm(x_, (D,), eps=1e-6), [x], dy)
out["layer_norm_noaffine"] = {"T": T, "D": D, "eps": 1e-6, "x": flat(x), "dy": flat(dy), "dx": dx}

# GELU tanh 近似
x = torch.randn(64) * 2
dy = torch.randn(64)
(dx,) = grads(lambda x_: F.gelu(x_, approximate="tanh"), [x], dy)
out["gelu_tanh"] = {"x": flat(x), "dy": flat(dy), "dx": dx}

# 非因果多頭注意力：輸入 q、k、v（T×H·hd）
T, H, hd = 6, 4, 4
q = torch.randn(T, H * hd)
k = torch.randn(T, H * hd)
v = torch.randn(T, H * hd)
dy = torch.randn(T, H * hd)


def mha(q_, k_, v_):
    qh = q_.reshape(T, H, hd).permute(1, 0, 2)
    kh = k_.reshape(T, H, hd).permute(1, 0, 2)
    vh = v_.reshape(T, H, hd).permute(1, 0, 2)
    a = F.scaled_dot_product_attention(qh, kh, vh, is_causal=False)
    return a.permute(1, 0, 2).reshape(T, H * hd)


dq, dk, dv = grads(mha, [q, k, v], dy)
out["mha_noncausal"] = {"T": T, "H": H, "hd": hd, "q": flat(q), "k": flat(k), "v": flat(v), "dy": flat(dy),
                        "dq": dq, "dk": dk, "dv": dv}

# 調變（modulate）：y[b,n,d] = xh[b,n,d]·(1 + s[b,d]) + sh[b,d]
B, N, D = 2, 4, 6
xh = torch.randn(B, N, D)
s = torch.randn(B, D) * 0.3
sh = torch.randn(B, D)
dy = torch.randn(B, N, D)
dxh, ds, dsh = grads(lambda a, c, e: a * (1 + c[:, None, :]) + e[:, None, :], [xh, s, sh], dy)
out["modulate"] = {"B": B, "N": N, "D": D, "xh": flat(xh), "s": flat(s), "sh": flat(sh), "dy": flat(dy),
                   "dxh": dxh, "ds": ds, "dsh": dsh}

json.dump(out, sys.stdout)

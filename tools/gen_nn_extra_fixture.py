"""產生 ops/nn_extra.js 的對拍期望值（PyTorch 與 diffusers 本身產生，不是我們的程式）。

用法（需要裝有 torch 與 diffusers 的 python，例如 E:\\Temp\\fa-diffusers-env）：
  python tools/gen_nn_extra_fixture.py > tools/nn_extra_fixture.json

每個運算的輸入也一起寫進 JSON，JS 測試用同樣的輸入比對。
"""
import json
import math
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "")
from diffusers.models.embeddings import get_timestep_embedding  # noqa: E402

torch.manual_seed(0)
out = {"generator": "torch %s + diffusers get_timestep_embedding" % torch.__version__}


def flat(t):
    return t.detach().reshape(-1).double().tolist()


# 1. 無仿射 LayerNorm（diffusers 的 norm_out 與 AdaLayerNormZero 使用 elementwise_affine=False，eps=1e-6）
T, D = 5, 8
x = torch.randn(T, D) * 2 + 0.3
out["layer_norm_noaffine"] = {"T": T, "D": D, "eps": 1e-6, "x": flat(x),
                              "y": flat(F.layer_norm(x, (D,), eps=1e-6))}

# 2. GELU tanh 近似（diffusers 的 gelu-approximate）
g = torch.randn(64) * 2
out["gelu_tanh"] = {"x": flat(g), "y": flat(F.gelu(g, approximate="tanh"))}

# 3. 非因果多頭注意力（token 數 T，頭數 H，每頭維度 hd；佈局 T×(H·hd) 列主序，頭依序切分）
T, H, hd = 6, 4, 4
q = torch.randn(T, H * hd)
k = torch.randn(T, H * hd)
v = torch.randn(T, H * hd)
qh = q.reshape(T, H, hd).permute(1, 0, 2)
kh = k.reshape(T, H, hd).permute(1, 0, 2)
vh = v.reshape(T, H, hd).permute(1, 0, 2)
att = F.scaled_dot_product_attention(qh, kh, vh, is_causal=False)     # H×T×hd
y = att.permute(1, 0, 2).reshape(T, H * hd)
out["mha_noncausal"] = {"T": T, "H": H, "hd": hd, "q": flat(q), "k": flat(k), "v": flat(v), "y": flat(y)}

# 4. 偏置加法（rows×cols 加上長度 cols 的偏置）
R, C = 5, 8
xb = torch.randn(R, C)
bb = torch.randn(C)
out["add_bias"] = {"R": R, "C": C, "x": flat(xb), "b": flat(bb), "y": flat(xb + bb)}

# 5. 正弦時間步嵌入（diffusers 的 CombinedTimestepLabelEmbeddings 用 256 維、flip_sin_to_cos=True、downscale_freq_shift=1）
ts = torch.tensor([0, 1, 7, 99, 500, 999], dtype=torch.long)
emb = get_timestep_embedding(ts, 256, flip_sin_to_cos=True, downscale_freq_shift=1)
out["timestep_sin"] = {"dim": 256, "flip_sin_to_cos": True, "downscale_freq_shift": 1, "t": ts.tolist(), "y": flat(emb)}

json.dump(out, sys.stdout)

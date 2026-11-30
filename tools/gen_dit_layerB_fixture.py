"""B 層對拍的期望值與權重（PyTorch／diffusers 產生）。

用法（需要裝有 torch 與 diffusers 的 python，例如 E:\\Temp\\fa-diffusers-env）：
  python tools/gen_dit_layerB_fixture.py > tools/dit_layerB_fixture.json

模型：diffusers.DiTTransformer2DModel 縮小版（2 頭、每頭 8 維，即 d＝16；2 層、patch 2、16×16×3、類別 42 個），隨機初始化（seed 0），eval 模式。
縮小的原因：fixture 要放進 git，原本 d＝64 的版本是 7.4MB；縮到 d＝16 後是數百 KB。這個縮小版只比對運算的正確性，不代表實驗尺寸。
輸出：全部權重（扁平列表＋形狀）、輸入、以及每一層的輸出（hook 取得），JS 端逐層比對。
前饋寬度：diffusers 預設 4 倍（F＝4·d）。
"""
import json
import sys

import torch

from diffusers import DiTTransformer2DModel

torch.manual_seed(0)
NUM_CLASSES = 42
model = DiTTransformer2DModel(
    num_attention_heads=2, attention_head_dim=8, in_channels=3, out_channels=3,
    num_layers=2, dropout=0.0, attention_bias=True, sample_size=16, patch_size=2,
    activation_fn="gelu-approximate", num_embeds_ada_norm=NUM_CLASSES, norm_type="ada_norm_zero",
    norm_elementwise_affine=False, norm_eps=1e-5,
)
model.eval()

# 隨機化所有參數（預設的 adaLN-Zero 線性層初始化為零，會讓比對沒有意義）
with torch.no_grad():
    for name, p in model.named_parameters():
        p.copy_(torch.randn_like(p) * 0.05)
    for name, b in model.named_buffers():
        pass

B = 2
x = torch.randn(B, 3, 16, 16)
t = torch.tensor([10, 500], dtype=torch.long)
labels = torch.tensor([3, 40], dtype=torch.long)

acts = {}


def hook(name):
    def f(mod, inp, out):
        acts[name] = out.detach().clone()
    return f


model.pos_embed.register_forward_hook(hook("patch_pos"))
for i, blk in enumerate(model.transformer_blocks):
    blk.register_forward_hook(hook("block%d" % i))
with torch.no_grad():
    cond = model.transformer_blocks[0].norm1.emb(t, labels, hidden_dtype=torch.float32)
    acts["cond"] = cond.clone()
    y = model(x, t, class_labels=labels).sample
acts["out"] = y.clone()


def flat(t_):
    # 寫成 8 位有效數字（相對誤差約 5e-9，遠小於比對門檻 1e-4），讓 fixture 保持數百 KB
    return {"shape": list(t_.shape), "data": [float("%.8g" % v) for v in t_.detach().reshape(-1).double().tolist()]}


out = {"generator": "torch %s + diffusers DiTTransformer2DModel（隨機初始化，seed 0，參數 N(0, 0.05²)）" % torch.__version__,
       "config": {"num_heads": 2, "head_dim": 8, "num_layers": 2, "in_channels": 3, "out_channels": 3,
                  "patch": 2, "H": 16, "W": 16, "num_classes": NUM_CLASSES, "eps_norm": 1e-5, "eps_out": 1e-6},
       "weights": {}, "input": {"x": flat(x), "t": t.tolist(), "labels": labels.tolist()}, "acts": {}}
for name, p in model.state_dict().items():
    out["weights"][name] = flat(p)
# 固定的 2D 正弦位置表（diffusers 的 PatchEmbed 以非持久緩衝區保存，不在 state_dict 內）
out["weights"]["pos_embed.pos_embed"] = flat(model.pos_embed.pos_embed)
for name, a in acts.items():
    out["acts"][name] = flat(a)
# ---- 損失：加噪（DDPMScheduler.add_noise）→ 模型 → MSE(ε̂, ε)，與 diffusers 訓練迴圈相同的式子 ----
from diffusers import DDIMScheduler, DDPMScheduler  # noqa: E402

sched_train = DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear", prediction_type="epsilon")
clean = torch.randn(B, 3, 16, 16) * 0.5
eps_loss = torch.randn(B, 3, 16, 16)
t_loss = torch.tensor([37, 812], dtype=torch.long)
with torch.no_grad():
    noisy = sched_train.add_noise(clean, eps_loss, t_loss)
    pred = model(noisy, t_loss, class_labels=labels).sample
    loss = torch.nn.functional.mse_loss(pred.float(), eps_loss.float())
out["loss"] = {"clean": flat(clean), "eps": flat(eps_loss), "t": t_loss.tolist(), "noisy": flat(noisy),
               "pred": flat(pred), "value": float(loss.item())}

# ---- 單步梯度：loss = MSE(model(noisy), ε)；對每個參數與對 noisy 輸入的梯度（PyTorch autograd）----
model.zero_grad()
noisy_g = noisy.clone().requires_grad_(True)
pred_g = model(noisy_g, t_loss, class_labels=labels).sample
loss_g = torch.nn.functional.mse_loss(pred_g.float(), eps_loss.float())
loss_g.backward()
out["grads"] = {"loss": float(loss_g.item()), "noisy": flat(noisy_g.grad), "params": {}}
for name, p in model.named_parameters():
    out["grads"]["params"][name] = flat(p.grad)
model.zero_grad()

# ---- DDIM 取樣（η＝0，4 步）：每一步的 x 與 torch 的排程器輸出 ----
sched_ddim = DDIMScheduler(num_train_timesteps=1000, beta_schedule="linear", prediction_type="epsilon", clip_sample=False)
sched_ddim.set_timesteps(4)
x_T = torch.randn(B, 3, 16, 16)
xs = [x_T.clone()]
ts_used = []
x = x_T.clone()
with torch.no_grad():
    for t_ in sched_ddim.timesteps:
        ts_used.append(int(t_))
        tt = torch.full((B,), int(t_), dtype=torch.long)
        eps_hat = model(x, tt, class_labels=labels).sample
        x = sched_ddim.step(eps_hat, t_, x, eta=0.0).prev_sample
        xs.append(x.clone())
out["ddim"] = {"num_steps": 4, "timesteps": ts_used, "alphas_cumprod": sched_ddim.alphas_cumprod.double().tolist(),
               "final_alpha_cumprod": float(sched_ddim.final_alpha_cumprod),
               "x_T": flat(x_T), "x_after_step": [flat(v) for v in xs[1:]], "x_final": flat(x)}

json.dump(out, sys.stdout)

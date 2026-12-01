"""PixArt 移植的整模型對拍 fixture（diffusers v0.35.2，Apache-2.0；權重與資料全部固定種子、小尺寸）。

內容（全部 Float64，鍵名為 diffusers state_dict 原樣）：
  init        ：初始 state_dict（＋本實驗的 text_emb.weight），含形狀
  pos         ：位置表（非持久緩衝區，形狀 [N,D]）
  batches     ：3 步、每步 B＝2 筆樣本的 token 輸入、目標 ε（token 排列）、時間步、詞元
  step_losses ：每步的損失（前向後、更新前）
  grads0      ：第 0 步的梯度（∂L/∂θ，鍵名原樣；損失為批次平均）
  final       ：3 步 AdamW（lr 1e-3，wd 0.01，β 0.9/0.999）後的權重
  ema         ：EMAModel（decay 0.9）在 3 步後的 shadow 參數（鍵名原樣）
  ddpm        ：DDPMScheduler 的 ᾱ（linear，T＝100）、add_noise 的範例（token 排列）
  ddim        ：DDIMScheduler（η＝0、4 步、set_alpha_to_one＝false）從固定雜訊取樣的每步 x 與最後結果（token 排列）

token 排列與 ops/pixart_cpu.js 相同：token n＝py·(W/p)＋px；pd 順序 (ph·p＋pw)·C＋c。
用法：<diffusers 環境的 python> tools/gen_pixart_train_fixture.py [--out tools/pixart_train_fixture.json]
"""
import argparse
import json
import os

import torch
from diffusers import DDIMScheduler, DDPMScheduler
from diffusers.models import PixArtTransformer2DModel
from diffusers.training_utils import EMAModel

H = W = 8
C = 3
P = 2
D = 16
HEADS = 2
HD = 8
LAYERS = 2
L_TOK = 3
VOCAB = 13
T = 100
B = 2
STEPS = 3
LR = 1e-3
DECAY = 0.9
Hp, Wp = H // P, W // P
N = Hp * Wp
PD = P * P * C


def flat(t):
    return [float(v) for v in t.detach().double().reshape(-1).tolist()]


def tok2img(tok):
    """tok (..., N, pd) → img (..., C, H, W)。"""
    lead = tok.shape[:-2]
    t5 = tok.reshape(*lead, Hp, Wp, P, P, C)
    nl = len(lead)
    perm = list(range(nl)) + [nl + 4, nl + 0, nl + 2, nl + 1, nl + 3]
    return t5.permute(*perm).reshape(*lead, C, H, W)


def img2tok(img):
    """img (..., C, H, W) → tok (..., N, pd)。"""
    lead = img.shape[:-3]
    nl = len(lead)
    t = img.reshape(*lead, C, Hp, P, Wp, P)
    perm = list(range(nl)) + [nl + 1, nl + 3, nl + 2, nl + 4, nl + 0]
    return t.permute(*perm).reshape(*lead, N, PD)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "pixart_train_fixture.json"))
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    m = PixArtTransformer2DModel(
        num_attention_heads=HEADS, attention_head_dim=HD, in_channels=C, out_channels=C, num_layers=LAYERS,
        dropout=0.0, cross_attention_dim=D, caption_channels=D, attention_bias=True, sample_size=H,
        patch_size=P, activation_fn="gelu-approximate", norm_type="ada_norm_single",
        norm_elementwise_affine=False, norm_eps=1e-6, use_additional_conditions=False,
    )
    emb = torch.nn.Embedding(VOCAB, D)
    with torch.no_grad():
        for _, p_ in m.named_parameters():
            p_.copy_(torch.randn_like(p_) * 0.1)
        m.scale_shift_table.copy_(torch.randn_like(m.scale_shift_table) * 0.3)
        for blk in m.transformer_blocks:
            blk.scale_shift_table.copy_(torch.randn_like(blk.scale_shift_table) * 0.3)
        emb.weight.copy_(torch.randn_like(emb.weight) * 0.5)
    m = m.double()
    emb = emb.double()

    def named():
        out = {k: v for k, v in m.named_parameters()}
        out["text_emb.weight"] = emb.weight
        return out

    init = {k: {"shape": list(v.shape), "data": flat(v)} for k, v in named().items()}
    pos_buf = flat(m.pos_embed.pos_embed.reshape(N, D))   # 非持久緩衝區（不在 state_dict）
    params = list(m.parameters()) + [emb.weight]
    opt = torch.optim.AdamW(params, lr=LR)   # 預設 wd 0.01、β 0.9/0.999、ε 1e-8
    ema = EMAModel(params, decay=DECAY, use_ema_warmup=False)

    # 固定的訓練批次（token 排列）
    g = torch.Generator().manual_seed(a.seed + 100)
    batches = []
    for s in range(STEPS):
        x_tok = torch.randn((B, N, PD), generator=g, dtype=torch.float64)
        tgt_tok = torch.randn((B, N, PD), generator=g, dtype=torch.float64)
        t = torch.randint(0, T, (B,), generator=g)
        toks = torch.randint(0, VOCAB - 1, (B, L_TOK), generator=g)   # 0..11（不含空詞 12；本測試不做條件丟棄）
        batches.append({"x": x_tok, "tgt": tgt_tok, "t": t, "toks": toks})

    step_losses, grads0 = [], None
    for s, bt in enumerate(batches):
        img = tok2img(bt["x"])
        tgt_img = tok2img(bt["tgt"])
        enc = emb(bt["toks"])
        out = m(hidden_states=img, encoder_hidden_states=enc, timestep=bt["t"]).sample
        loss = torch.nn.functional.mse_loss(out, tgt_img)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if s == 0:
            grads0 = {k: flat(v.grad) for k, v in named().items()}
        step_losses.append(float(loss.detach()))
        opt.step()
        ema.step(params)

    final = {k: flat(v) for k, v in named().items()}
    ema_sd = {}
    names = list(named().keys())
    for k, shadow in zip(names, ema.shadow_params):
        ema_sd[k] = flat(shadow)

    # DDPM：排程與 add_noise
    dd = DDPMScheduler(num_train_timesteps=T, beta_schedule="linear", beta_start=1e-4, beta_end=0.02, prediction_type="epsilon", clip_sample=False)
    ac = [float(v) for v in dd.alphas_cumprod.double().tolist()]
    g2 = torch.Generator().manual_seed(a.seed + 200)
    x0_tok = torch.randn((1, N, PD), generator=g2, dtype=torch.float64)
    nz_tok = torch.randn((1, N, PD), generator=g2, dtype=torch.float64)
    t_noise = torch.tensor([10], dtype=torch.long)
    xt_img = dd.add_noise(tok2img(x0_tok), tok2img(nz_tok), t_noise)
    xt_tok = img2tok(xt_img)

    # DDIM：4 步，模型固定在 3 步後的權重，eval
    m.eval()
    ddim = DDIMScheduler(num_train_timesteps=T, beta_schedule="linear", beta_start=1e-4, beta_end=0.02,
                         prediction_type="epsilon", set_alpha_to_one=False, clip_sample=False)
    ddim.set_timesteps(4)
    timesteps = [int(v) for v in ddim.timesteps.tolist()]
    g3 = torch.Generator().manual_seed(a.seed + 300)
    x_init_tok = torch.randn((1, N, PD), generator=g3, dtype=torch.float64)
    x_img = tok2img(x_init_tok)
    xs = [flat(x_init_tok)]
    enc0 = emb(torch.tensor([[2, 7, 10]]))
    with torch.no_grad():
        for tt in timesteps:
            eps_img = m(hidden_states=x_img, encoder_hidden_states=enc0, timestep=torch.tensor([tt])).sample
            x_img = ddim.step(eps_img, tt, x_img).prev_sample
            xs.append(flat(img2tok(x_img)))

    # DDPM 祖先取樣的一步（variance_type＝fixed_small，clip_sample 關閉）：t＝50 與 t＝0 各一次；雜訊由固定種子產生並存入 fixture
    dd2 = DDPMScheduler(num_train_timesteps=T, beta_schedule="linear", beta_start=1e-4, beta_end=0.02, prediction_type="epsilon", clip_sample=False)
    g4 = torch.Generator().manual_seed(a.seed + 400)
    ddpm_steps = []
    for tt in (50, 0):
        xs_tok = torch.randn((1, N, PD), generator=g4, dtype=torch.float64)
        eps_tok = torch.randn((1, N, PD), generator=g4, dtype=torch.float64)
        gen_noise = torch.Generator().manual_seed(a.seed + 500 + tt)
        out_img = dd2.step(tok2img(eps_tok), tt, tok2img(xs_tok), generator=gen_noise).prev_sample
        noise_ref = torch.randn(tok2img(xs_tok).shape, generator=torch.Generator().manual_seed(a.seed + 500 + tt), dtype=torch.float64)
        ddpm_steps.append({"t": tt, "x": flat(xs_tok), "eps": flat(eps_tok), "noise": flat(img2tok(noise_ref)), "out": flat(img2tok(out_img))})
    fx = {
        "cfg": {"H": H, "W": W, "C": C, "P": P, "D": D, "heads": HEADS, "hd": HD, "L": LAYERS, "N": N, "pd": PD, "vocab": VOCAB, "T": T},
        "init": init,
        "pos": pos_buf,
        "batches": [{"x": flat(bt["x"]), "tgt": flat(bt["tgt"]), "t": bt["t"].tolist(), "toks": bt["toks"].tolist()} for bt in batches],
        "step_losses": step_losses,
        "grads0": grads0,
        "final": final,
        "ema_decay": DECAY,
        "ema": ema_sd,
        "lr": LR,
        "ddpm": {"alphas_cumprod": ac, "x0": flat(x0_tok), "noise": flat(nz_tok), "t": int(t_noise[0]), "xt": flat(xt_tok)},
        "ddpm_step": ddpm_steps,
        "ddim": {"steps": 4, "timesteps": timesteps, "xs": xs, "toks": [2, 7, 10]},
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(fx, f)
    print("wrote", a.out, "bytes", os.path.getsize(a.out), "losses", step_losses, "ddim timesteps", timesteps)


if __name__ == "__main__":
    main()

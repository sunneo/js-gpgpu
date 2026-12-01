"""PixArt 風格文字條件模型（交叉注意力）的 B 層 fixture：用 diffusers（0.35.2，Apache-2.0）的 PixArtTransformer2DModel，
以 Float64 逐層擷取前向中間值，供 ops/pixart_cpu.js 逐元素對拍。

設定刻意小（與 js-gpgpu 既有 B 層 fixture 同等級）：8×8×3 圖、patch 2（N＝16 個 token，pd＝12）、D＝16（2 頭、hd 8）、
2 區塊、文字 3 個詞元、詞表 13、交叉注意力維度＝D。所有權重以 N(0, 0.1) 重新隨機（含 scale_shift_table），避免零初始化讓比對失去意義。

token 排列（與 JS 端相同）：token n＝py·(W/p)＋px；token 內 pd 的順序為 (ph·p＋pw)·C＋c。
輸出：tools/pixart_fixture.json（權重扁平、中間值全部為 Float64 完整精度）。
用法：<diffusers 環境的 python> tools/gen_pixart_fixture.py [--out tools/pixart_fixture.json]
"""
import argparse
import json
import math
import os

import torch
from diffusers.models import PixArtTransformer2DModel

H = W = 8
C = 3
P = 2
D = 16
HEADS = 2
HD = 8
LAYERS = 2
L_TOK = 3
VOCAB = 13
TSTEPS = 100


def flat(t):
    return [float(v) for v in t.detach().double().reshape(-1).tolist()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "pixart_fixture.json"))
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    m = PixArtTransformer2DModel(
        num_attention_heads=HEADS, attention_head_dim=HD, in_channels=C, out_channels=C, num_layers=LAYERS,
        dropout=0.0, cross_attention_dim=D, caption_channels=D, attention_bias=True, sample_size=H,
        patch_size=P, activation_fn="gelu-approximate", norm_type="ada_norm_single",
        norm_elementwise_affine=False, norm_eps=1e-6, use_additional_conditions=False,
    )
    emb = torch.nn.Embedding(VOCAB, D)
    # 全部權重重新隨機（不保留 diffusers 的初始化；pos_embed 是固定的 sincos 緩衝區，保留）
    with torch.no_grad():
        for name, p_ in m.named_parameters():
            p_.copy_(torch.randn_like(p_) * 0.1)
        m.scale_shift_table.copy_(torch.randn_like(m.scale_shift_table) * 0.3)
        for blk in m.transformer_blocks:
            blk.scale_shift_table.copy_(torch.randn_like(blk.scale_shift_table) * 0.3)
        emb.weight.copy_(torch.randn_like(emb.weight) * 0.5)
    m = m.double().eval()
    emb = emb.double().eval()

    g = torch.Generator().manual_seed(a.seed + 1)
    img = torch.randn((1, C, H, W), generator=g, dtype=torch.float64)
    t = torch.tensor([37], dtype=torch.long)
    toks = torch.tensor([[2, 7, 10]], dtype=torch.long)   # 紅色、圓形、左邊（詞表編號依 diffusers_shape_text.py：6 色、3 形、3 位）

    Hp, Wp = H // P, W // P
    N = Hp * Wp
    pd = P * P * C
    # 圖 → token（與 JS 相同的排列）
    x_tok = torch.zeros(N, pd, dtype=torch.float64)
    for py in range(Hp):
        for px in range(Wp):
            n = py * Wp + px
            for ph in range(P):
                for pw in range(P):
                    for c in range(C):
                        x_tok[n, (ph * P + pw) * C + c] = img[0, c, py * P + ph, px * P + pw]

    with torch.no_grad():
        ref_full = m(hidden_states=img, encoder_hidden_states=emb(toks), timestep=t).sample   # (1, C, H, W)

        # ---- 中間值（沿用 diffusers 的子模組，逐步擷取）----
        xpe = m.pos_embed(img)                                  # (1, N, D)：patch 卷積＋固定 sincos 位置
        # 正弦時間步：以 Float64 手算（與 diffusers Timesteps：num_channels 256、flip_sin_to_cos、downscale 0 相同式子）
        half = 128
        fr = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float64) / half)
        arg = t.double()[:, None] * fr[None, :]
        e_sin = torch.cat([torch.cos(arg), torch.sin(arg)], dim=-1)   # (1, 256)
        e_sin_f32 = m.adaln_single.emb.time_proj(t)                   # diffusers 的 float32 路徑，只用來驗證上式
        assert (e_sin_f32.double() - e_sin).abs().max().item() < 1e-5, "時間步嵌入的手算式與 diffusers 不符"
        e = m.adaln_single.emb.timestep_embedder(e_sin)         # (1, D)
        six = m.adaln_single.linear(torch.nn.functional.silu(e))  # (1, 6D)
        txt = emb(toks).double()                                # (1, 3, D)
        text = m.caption_projection(txt)                        # (1, 3, D)
        h = xpe
        blk_out = []
        for blk in m.transformer_blocks:
            h = blk(h, attention_mask=None, encoder_hidden_states=text, encoder_attention_mask=None,
                    timestep=six, cross_attention_kwargs=None, class_labels=None)
            blk_out.append(h.clone())
        shift, scale = (m.scale_shift_table[None] + e[:, None]).chunk(2, dim=1)
        hn = m.norm_out(h)
        hn = hn * (1 + scale) + shift
        proj = m.proj_out(hn)                                   # (1, N, pd)
        # 與完整前向一致（檢查擷取步驟沒有寫錯）
        out_tok_check = proj.squeeze(0)
        ref_tok = torch.zeros(N, pd, dtype=torch.float64)
        for py in range(Hp):
            for px in range(Wp):
                n = py * Wp + px
                for ph in range(P):
                    for pw in range(P):
                        for c in range(C):
                            ref_tok[n, (ph * P + pw) * C + c] = ref_full[0, c, py * P + ph, px * P + pw]
        # 完整前向用 diffusers 的 float32 時間步路徑，所以只允許 1e-5 的差（來源：time_proj 的精度）
        assert (out_tok_check - ref_tok).abs().max().item() < 1e-5, "逐步擷取與完整前向不一致"

    # ---- 權重（JS 端的名稱）----
    pe_W = m.pos_embed.proj.weight.detach().double()          # (D, C, P, P)
    # 重排成 (D, pd)，pd 的順序 (ph·P＋pw)·C＋c
    pe_Wt = torch.zeros(D, pd, dtype=torch.float64)
    for ph in range(P):
        for pw in range(P):
            for c in range(C):
                pe_Wt[:, (ph * P + pw) * C + c] = pe_W[:, c, ph, pw]
    W_out = {
        "img": flat(img), "x_tok": flat(x_tok), "toks": toks[0].tolist(), "t": int(t[0]),
        "N": N, "pd": pd, "D": D, "heads": HEADS, "hd": HD, "L": LAYERS, "C": C, "P": P, "H": H, "W": W,
        "pe_W": flat(pe_Wt), "pe_b": flat(m.pos_embed.proj.bias),
        "pos": flat(m.pos_embed.pos_embed.reshape(N, D)),
        "t_lin1_W": flat(m.adaln_single.emb.timestep_embedder.linear_1.weight), "t_lin1_b": flat(m.adaln_single.emb.timestep_embedder.linear_1.bias),
        "t_lin2_W": flat(m.adaln_single.emb.timestep_embedder.linear_2.weight), "t_lin2_b": flat(m.adaln_single.emb.timestep_embedder.linear_2.bias),
        "ada_W": flat(m.adaln_single.linear.weight), "ada_b": flat(m.adaln_single.linear.bias),
        "cap_lin1_W": flat(m.caption_projection.linear_1.weight), "cap_lin1_b": flat(m.caption_projection.linear_1.bias),
        "cap_lin2_W": flat(m.caption_projection.linear_2.weight), "cap_lin2_b": flat(m.caption_projection.linear_2.bias),
        "emb_table": flat(emb.weight),
        "norm_out_sst": flat(m.scale_shift_table), "proj_out_W": flat(m.proj_out.weight), "proj_out_b": flat(m.proj_out.bias),
        "blocks": [],
        "ref": {
            "xpe": flat(xpe.reshape(N, D)), "e_sin": flat(e_sin), "e": flat(e), "six": flat(six), "text": flat(text.reshape(L_TOK, D)),
            "blk_out": [flat(b.reshape(N, D)) for b in blk_out], "eps_tok": flat(out_tok_check),   # Float64 路徑（與上面的中間值同一套數學）；完整前向用 float32 時間步，差 1e-8 級，另外只做 1e-5 的檢查
        },
    }
    for blk in m.transformer_blocks:
        b = {
            "sst": flat(blk.scale_shift_table),
            "a1_q_W": flat(blk.attn1.to_q.weight), "a1_q_b": flat(blk.attn1.to_q.bias),
            "a1_k_W": flat(blk.attn1.to_k.weight), "a1_k_b": flat(blk.attn1.to_k.bias),
            "a1_v_W": flat(blk.attn1.to_v.weight), "a1_v_b": flat(blk.attn1.to_v.bias),
            "a1_o_W": flat(blk.attn1.to_out[0].weight), "a1_o_b": flat(blk.attn1.to_out[0].bias),
            "a2_q_W": flat(blk.attn2.to_q.weight), "a2_q_b": flat(blk.attn2.to_q.bias),
            "a2_k_W": flat(blk.attn2.to_k.weight), "a2_k_b": flat(blk.attn2.to_k.bias),
            "a2_v_W": flat(blk.attn2.to_v.weight), "a2_v_b": flat(blk.attn2.to_v.bias),
            "a2_o_W": flat(blk.attn2.to_out[0].weight), "a2_o_b": flat(blk.attn2.to_out[0].bias),
            "ff1_W": flat(blk.ff.net[0].proj.weight), "ff1_b": flat(blk.ff.net[0].proj.bias),
            "ff2_W": flat(blk.ff.net[2].weight), "ff2_b": flat(blk.ff.net[2].bias),
        }
        W_out["blocks"].append(b)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(W_out, f)
    print("wrote", a.out, "bytes", os.path.getsize(a.out), "N", N, "pd", pd, "D", D)


if __name__ == "__main__":
    main()

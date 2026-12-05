# LFM3-Omni speech generator in PyTorch, a line-by-line copy of llama.cpp tools/mtmd/models/lfm3a-gen.cpp
# (depthformer GEN_CODE pass + liquid-codec GEN_WAV), weights from the mmproj GGUF. Used to export fixed-shape
# graphs for the Tensor G6 NPU and to check them against ggml reference dumps (LFM3A_DUMP).
import os, sys, math, numpy as np, torch, torch.nn.functional as F
if os.environ.get('GGUF_PY'): sys.path.insert(0, os.environ['GGUF_PY'])   # gguf-py of a llama.cpp tree with LFM3 support
from gguf import GGUFReader
from gguf.quants import dequantize

N_CB, N_VOCAB, D, NH, NKV, HD, EPS, THETA = 12, 2017, 1024, 32, 8, 32, 1e-5, 1e6

def load(path, prefix='a.gen.'):
    r = GGUFReader(path); w = {}
    for t in r.tensors:
        if t.name.startswith(prefix):
            a = dequantize(t.data, t.tensor_type).astype(np.float32)
            w[t.name] = torch.from_numpy(a.reshape([int(x) for x in reversed(t.shape)]).copy())
    return w

def rms(x, w, eps=EPS):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

def rope_neox(x, pos, theta):            # x [n, h, d], pos [n]
    d = x.shape[-1]; half = d // 2
    inv = theta ** (-torch.arange(0, half, dtype=torch.float32) * 2 / d)
    ang = pos.float()[:, None] * inv[None, :]
    c, s = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)

class Depth(torch.nn.Module):
    """one MaskGIT pass: backbone hidden h [1,2048] + per-codebook input rows tokmix [12,1024] -> logits [12,2017]"""
    def __init__(self, w):
        super().__init__(); p = 'a.gen.code.'
        g = lambda n: torch.nn.Parameter(w[p + n], requires_grad=False)
        self.proj_w, self.proj_b = g('proj_in.weight'), g('proj_in.bias')
        self.L = []
        for i in range(3):
            q = lambda n: g(f'blk.{i}.{n}')
            L = dict(ln1=q('ln1.weight'), ln2=q('ln2.weight'), wq=q('attn_q.weight'), wk=q('attn_k.weight'), wv=q('attn_v.weight'),
                     qn=q('attn_q_norm.weight'), kn=q('attn_k_norm.weight'), wg=q('attn_gate.weight'), wo=q('attn_out.weight'),
                     fg=q('ffn_gate.weight'), fu=q('ffn_up.weight'), fd=q('ffn_down.weight'))
            for k, v in L.items(): self.register_parameter(f'l{i}_{k}', v)
            self.L.append(L)
        self.out_norm, self.head_norm, self.embd = g('output_norm.weight'), g('head_norm.weight'), g('embd.weight')
        self.register_buffer('pos', torch.arange(N_CB, dtype=torch.int32), persistent=False)

    def forward(self, h, tokmix):
        cur = (h @ self.proj_w.T + self.proj_b).reshape(N_CB, D) + tokmix
        for L in self.L:
            x = rms(cur, L['ln1'])
            q = rms((x @ L['wq'].T).reshape(N_CB, NH, HD), L['qn'])
            k = rms((x @ L['wk'].T).reshape(N_CB, NKV, HD), L['kn'])
            v = (x @ L['wv'].T).reshape(N_CB, NKV, HD)
            q, k = rope_neox(q, self.pos, THETA), rope_neox(k, self.pos, THETA)
            k = k.repeat_interleave(NH // NKV, dim=1); v = v.repeat_interleave(NH // NKV, dim=1)   # q head i -> kv head i/4
            a = torch.softmax(torch.einsum('qhd,khd->hqk', q, k) / math.sqrt(HD), -1)
            o = torch.einsum('hqk,khd->qhd', a, v)
            o = o * torch.sigmoid(x @ L['wg'].T)[:, :, None]
            cur = cur + o.reshape(N_CB, D) @ L['wo'].T
            y = rms(cur, L['ln2'])
            cur = cur + (F.silu(y @ L['fg'].T) * (y @ L['fu'].T)) @ L['fd'].T
        cur = rms(rms(cur, self.out_norm), self.head_norm)
        return torch.einsum('cvd,cd->cv', self.embd, cur)

def tokmix(w, codes):
    """host side: revealed codebook i -> its code row, masked (-1) -> the mask embedding"""
    E, m = w['a.gen.code.embd.weight'], w['a.gen.code.mask_embd']
    return torch.stack([E[i, c] if c >= 0 else m for i, c in enumerate(codes)])

def feedback(w, codes):
    O = w['a.gen.code.out_embd.weight']
    return sum(O[c + i * N_VOCAB] for i, c in enumerate(codes))

def cos(a, b):
    a, b = a.flatten().double(), b.flatten().double(); return float(a @ b / (a.norm() * b.norm()))

def check_depth(mm, ref):
    w = load(mm); dep = Depth(w).eval()
    rd = lambda n, dt=np.float32: torch.from_numpy(np.fromfile(f'{ref}/{n}.bin', dtype=dt).copy())
    for f in range(3):
        h = rd(f'f{f}_h0').reshape(1, -1)
        for p in range(3):
            codes = rd(f'f{f}_codes_in{p}', np.int32).tolist()
            lg = dep(h, tokmix(w, codes)); r = rd(f'f{f}_logits{p}').reshape(N_CB, N_VOCAB)
            print(f'frame {f} pass {p}: masked {sum(c < 0 for c in codes):2d}  logits cos {cos(lg, r):.6f}  max|d| {float((lg - r).abs().max()):.4f}  argmax same {int((lg.argmax(1) == r.argmax(1)).sum())}/12')
        fb = feedback(w, rd(f'f{f}_codes_all0', np.int32).tolist()); rf = rd(f'f{f}_fb0')
        print(f'frame {f} feedback cos {cos(fb, rf):.6f} max|d| {float((fb - rf).abs().max()):.5f}')

# ---------------------------------------------------------------- codec (GEN_WAV), one codec frame per call
CD, CNH, CNKV, CHD, SWA, FS, NBINS = 512, 8, 2, 64, 30, 6, 641
PREFIX = SWA - 1
NEG = -30000.0   # additive mask, finite for fp16

class Codec(torch.nn.Module):
    """q48 [1,48] (FSQ levels of the 12 codes) + rope cos/sin [6,32] + mask [6,35] + states -> polar STFT frames [6,1282] + states"""
    def __init__(self, w):
        super().__init__(); p = 'a.gen.wav.'
        g = lambda n: torch.nn.Parameter(w[p + n], requires_grad=False)
        self.qo_w, self.qo_b = g('quant.first.out_proj.weight'), g('quant.first.out_proj.bias')
        self.in_w, self.in_b = g('tfm.in_proj.weight'), g('tfm.in_proj.bias')
        self.out_w, self.out_b, self.onorm = g('tfm.out_proj.weight'), g('tfm.out_proj.bias'), g('tfm.output_norm.weight')
        self.L = []
        for i in range(8):
            has = lambda n: (p + f'tfm.blk.{i}.{n}') in w
            q = lambda n: g(f'tfm.blk.{i}.{n}')
            L = dict(conv=has('conv_dw.weight'), ln1=q('ln1.weight'), ln2=q('ln2.weight'), pn=q('attn_post_norm.weight'),
                     fn=q('ffn_post_norm.weight'), fg=q('ffn_gate.weight'), fu=q('ffn_up.weight'), fd=q('ffn_down.weight'))
            names = ['conv_dw.weight', 'conv_pw1.weight', 'conv_pw2.weight'] if L['conv'] else \
                    ['attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_q_norm.weight', 'attn_k_norm.weight', 'attn_gate.weight', 'attn_out.weight']
            for n in names: L[n.split('.')[0]] = q(n)
            for k, v in L.items():
                if isinstance(v, torch.nn.Parameter): self.register_parameter(f'l{i}_{k}', v)
            self.L.append(L)
        self.conv_ids = [i for i, L in enumerate(self.L) if L['conv']]
        self.attn_ids = [i for i, L in enumerate(self.L) if not L['conv']]

    def forward(self, q48, rcos, rsin, mask, *states):
        # states: conv_i [6,512] for conv layers, then k_i, v_i [29,128] for attn layers (time-major)
        nc = len(self.conv_ids); cst = list(states[:nc]); kv = list(states[nc:])
        x0 = (q48 @ self.qo_w.T + self.qo_b) @ self.in_w.T + self.in_b          # [1,512]
        cur = x0.expand(FS, CD)                                                 # nearest upsampling, 6 positions
        outs_c, outs_kv = [], []
        ci = ai = 0
        for L in self.L:
            x = rms(cur, L['ln1'])
            if L['conv']:
                bcx = x @ L['conv_pw1'].T
                b, c, xx = bcx[:, :CD], bcx[:, CD:2 * CD], bcx[:, 2 * CD:]
                bx = torch.cat([cst[ci], b * xx], 0)                            # [6+6, 512], time-major
                outs_c.append(bx[FS:])                                          # last 6 taps
                wdw = L['conv_dw']                                              # [512, 7]
                conv = torch.stack([(bx[t:t + 7] * wdw.T).sum(0) for t in range(FS)])
                o = (c * conv) @ L['conv_pw2'].T
                ci += 1
            else:
                qh = rms((x @ L['attn_q'].T).reshape(FS, CNH, CHD), L['attn_q_norm'])
                kh = rms((x @ L['attn_k'].T).reshape(FS, CNKV, CHD), L['attn_k_norm'])
                vh = x @ L['attn_v'].T
                rot = lambda t: torch.cat([t[..., :CHD // 2] * rcos[:, None] - t[..., CHD // 2:] * rsin[:, None],
                                           t[..., CHD // 2:] * rcos[:, None] + t[..., :CHD // 2] * rsin[:, None]], -1)
                qh, kh = rot(qh), rot(kh)
                K = torch.cat([kv[2 * ai], kh.reshape(FS, CNKV * CHD)], 0)       # [35,128]
                V = torch.cat([kv[2 * ai + 1], vh], 0)
                outs_kv += [K[FS:], V[FS:]]
                Kh = K.reshape(-1, CNKV, CHD).repeat_interleave(CNH // CNKV, 1)
                Vh = V.reshape(-1, CNKV, CHD).repeat_interleave(CNH // CNKV, 1)
                a = torch.softmax(torch.einsum('qhd,khd->hqk', qh, Kh) / math.sqrt(CHD) + mask[None], -1)
                o = torch.einsum('hqk,khd->qhd', a, Vh) * torch.sigmoid(x @ L['attn_gate'].T)[:, :, None]
                o = o.reshape(FS, CD) @ L['attn_out'].T
                ai += 1
            cur = cur + rms(o, L['pn'])
            y = rms(cur, L['ln2'])
            cur = cur + rms((F.silu(y @ L['fg'].T) * (y @ L['fu'].T)) @ L['fd'].T, L['fn'])
        feats = rms(cur, self.onorm) @ self.out_w.T + self.out_b                 # [6,1282]
        return (feats, *outs_c, *outs_kv)

def codec_host_inputs(w, codes, base):
    """FSQ lookup (host), rope tables and the sliding-window mask for positions base..base+5"""
    cb = w['a.gen.wav.quant.first.codebook.weight']                            # [2016, 4]
    q48 = torch.cat([cb[c] for c in codes]).reshape(1, 48)
    pos = torch.arange(base, base + FS, dtype=torch.float32)
    inv = 1e6 ** (-torch.arange(0, CHD // 2, dtype=torch.float32) * 2 / CHD)
    ang = pos[:, None] * inv[None]
    mask = torch.full((FS, PREFIX + FS), NEG)
    for qi in range(FS):
        for j in range(qi, qi + PREFIX + 1):
            if base - PREFIX + j >= 0: mask[qi, j] = 0.0
    return q48, torch.cos(ang), torch.sin(ang), mask

def codec_zero_states(cod):
    return [torch.zeros(FS, CD) for _ in cod.conv_ids] + [torch.zeros(PREFIX, CNKV * CHD) for _ in range(2 * len(cod.attn_ids))]

def check_codec(w, ref, n=20):
    cod = Codec(w).eval(); st = codec_zero_states(cod); base = 0
    for i in range(n):
        codes = np.fromfile(f'{ref}/wav{i}_codes.bin', dtype=np.int32).tolist()
        out = cod(*codec_host_inputs(w, codes, base), *st); st = list(out[1:]); base += FS
        r = torch.from_numpy(np.fromfile(f'{ref}/wav{i}_feats.bin', dtype=np.float32).copy()).reshape(FS, 2 * NBINS)
        if i < 4 or i % 5 == 4:
            print(f'codec call {i:2d}: feats cos {cos(out[0], r):.6f}  max|d| {float((out[0] - r).abs().max()):.4f}  (|ref| max {float(r.abs().max()):.2f})')

if __name__ == '__main__':
    mm, ref = sys.argv[1], sys.argv[2]
    if 'depth' in sys.argv[3:]: check_depth(mm, ref)
    if 'codec' in sys.argv[3:]: check_codec(load(mm), ref)

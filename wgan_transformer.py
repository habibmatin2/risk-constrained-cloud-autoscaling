# -*- coding: utf-8 -*-
"""
wgan_transformer.py — فاز ۲: معماری هسته مدل (Generator Transformer + WGAN Critic)
پیش‌بینی زودهنگام بار کاری ابر برای جلوگیری از بحران‌های ترافیکی با هوش مصنوعی

اجزا:
  * SinusoidalPositionalEncoding — حفظ ترتیب زمانی با بردارهای زمانی فرکانسی
  * GeneratorTransformer  (مولد):
        Linear Projection (F → d_model=128) + Positional Encoding
        بلوک‌های Multi-Head Attention (۴ تا ۸ هد) برای همبستگی کوتاه/بلندمدت
        دکودر با «کوئری‌های یادگرفته‌شده آینده» (T_out توکن) → دو شاخه خروجی:
              μ_t  (میانگین بار)        و  σ_t  (نااطمینانی مدل؛ softplus ≥ σ_min)
  * WGANCritic (منتقد واسرشتین):
        Conv1D + LeakyReLU(0.2) — بدون لایه نرمال‌سازی (قانون WGAN-GP برای معتبر ماندن گرادیان)
        خروجی: اسکالر — «طبیعی بودن» پنجره ترافیک نسبت به توزیع کلاستر واقعی
"""

import math
import torch
import torch.nn as nn

# ------------------------------------------------------------------- مولد


class SinusoidalPositionalEncoding(nn.Module):
    """PE(x_{2i})   = sin(x / 10000^{2i/d_model}) ،  PE(x_{2i+1}) = cos(x / 10000^{2i/d_model})"""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))          # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # x: [B, L, d_model]
        return self.dropout(x + self.pe[:, : x.size(1)])


class GeneratorTransformer(nn.Module):
    """مولد ترنسفورمر با سرِ آگاه از عدم‌قطعیت: خروجی (μ, σ) برای هر گام آینده و هر ویژگی."""

    def __init__(self, n_features: int, t_out: int, d_model: int = 128,
                 nhead: int = 8, num_encoder_layers: int = 3,
                 num_decoder_layers: int = 2, dim_feedforward: int = 256,
                 dropout: float = 0.1, sigma_min: float = 1e-3):
        super().__init__()
        assert 4 <= nhead <= 8, "طبق طرح پروژه: ۴ تا ۸ هد توجه موازی"
        self.t_out, self.n_features, self.sigma_min = t_out, n_features, sigma_min
        self.d_model = d_model

        # ۱) Linear Projection + Positional Encoding
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=1024, dropout=dropout)

        # ۲) انکودر Multi-Head Attention روی تاریخچه (T_in توکن)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers)

        # ۳) دکودر: T_out کوئری یادگرفته‌شده (هر گام آینده) به انکودر cross-attention می‌کند
        self.future_queries = nn.Parameter(torch.randn(t_out, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation="gelu")
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_decoder_layers)

        # ۴) خروجی چندشاخه:  ŷ_t = (μ_t, σ_t)
        self.mu_head = nn.Linear(d_model, n_features)
        self.sigma_head = nn.Linear(d_model, n_features)
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor):
        """x: [B, T_in, F]  →  mu: [B, T_out, F] ، sigma: [B, T_out, F] (هر دو مثبت/مثبت‌سالپ)"""
        h = self.pos_enc(self.input_proj(x) * math.sqrt(self.d_model))
        memory = self.encoder(h)                                    # [B, T_in, d_model]
        q = self.future_queries.unsqueeze(0).expand(x.size(0), -1, -1)
        dec = self.decoder(q, memory)                               # [B, T_out, d_model]
        mu = self.mu_head(dec)
        sigma = self.softplus(self.sigma_head(dec)) + self.sigma_min
        return mu, sigma

    def sample(self, mu, sigma, stochastic: bool = False, generator=None):
        """پنجره ساختگی X_fake برای منتقد: در حالت قطعی μ و در حالت تصادفی μ + σ·ε (ترفند بازپارامتری)."""
        if not stochastic:
            return mu
        eps = torch.randn_like(mu) if generator is None else \
            torch.randn(mu.shape, generator=generator, dtype=mu.dtype)
        return mu + sigma * eps


# ------------------------------------------------------------------- منتقد


class WGANCritic(nn.Module):
    """منتقد واسرشتین: Conv1D عمیق با LeakyReLU(0.2)؛ خروجی اسکالر D(x) ∈ R.
    توجه: هیچ BatchNorm/LayerNorm در منتقد — Gradient Penalty نیازمند گرادیان «نرم» است."""

    def __init__(self, n_features: int, window_len: int, channels=(64, 128, 128, 64)):
        super().__init__()
        blocks, c_in = [], n_features
        for c_out in channels:
            blocks += [nn.Conv1d(c_in, c_out, kernel_size=5, padding=2), nn.LeakyReLU(0.2)]
            c_in = c_out
        self.conv = nn.Sequential(*blocks)
        self.flat = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(channels[-1] * window_len, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
        )
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, F] (پنجره واقعی یا ساختگی) → D(x): [B]"""
        h = self.conv(x.transpose(1, 2))            # → [B, C, T]
        return self.fc(self.flat(h)).squeeze(-1)    # → [B]


# ------------------------------------------------------------------- توابع ضرر (فاز ۳ هم از همین‌جا import می‌شود)


def gradient_penalty(critic: nn.Module, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    """L_GP = ( ||∇_x̂ D(x̂)||₂ − 1 )²  با  x̂ = ε·X_real + (1−ε)·X_fake  (WGAN-GP، λ در فراخواننده ضرب می‌شود)"""
    eps = torch.rand(real.size(0), 1, 1, device=real.device, dtype=real.dtype)
    x_hat = (eps * real + (1.0 - eps) * fake).requires_grad_(True)
    d_hat = critic(x_hat)
    grads = torch.autograd.grad(
        outputs=d_hat, inputs=x_hat,
        grad_outputs=torch.ones_like(d_hat),
        create_graph=True, retain_graph=True)[0]
    return ((grads.norm(2, dim=(1, 2)) - 1.0) ** 2).mean()


def critic_loss(critic, real, fake, lambda_gp: float = 10.0):
    """L_D = E[D(X_fake)] − E[D(X_real)] + λ·L_GP   (واسرشتین: ماکزیمم فاصله EM با حداقل‌سازی همین عبارت)"""
    return critic(fake).mean() - critic(real).mean() + lambda_gp * gradient_penalty(critic, real, fake)


def gaussian_nll(mu, sigma, target):
    """NLL گوسی: E[ ½·log(2πσ²) + (y−μ)²/(2σ²) ] — مدل‌سازی عدم‌قطعیت با گوسی"""
    return 0.5 * (torch.log(2 * math.pi * sigma ** 2) + (target - mu) ** 2 / (sigma ** 2)).mean()


def quantile_loss(mu, sigma, target, quantiles=(0.1, 0.5, 0.9)):
    """Pinball Loss روی کوانتیل‌های استخراج‌شده از (μ, σ): q = μ + z_q·σ"""
    zs = torch.tensor([_norm_ppf(q) for q in quantiles], dtype=mu.dtype, device=mu.device)
    loss = 0.0
    for z in zs:
        q_pred = mu + z * sigma
        err = target - q_pred
        tau = _quantile_of_z(float(z))          # τ مربوط به کوانتیل گوسی همان z
        loss = loss + torch.mean(torch.max(tau * err, (tau - 1.0) * err))
    return loss / len(quantiles)


def _quantile_of_z(z: float) -> float:
    """τ مربوط به z گوسی (برای pinball)."""
    from statistics import NormalDist
    return NormalDist().cdf(z)


def _norm_ppf(q: float) -> float:
    from statistics import NormalDist
    return NormalDist().inv_cdf(q)


def generator_loss(critic, fake, mu, sigma, target, alpha: float = 10.0,
                   pred_loss: str = "nll", quantiles=(0.1, 0.5, 0.9),
                   adv_weight: float = 1.0):
    """L_G = β·(−E[D(X_fake)]) + α·Loss_Prediction  — فریب منتقد + پایبندی به واقعیت.
    β = adv_weight: با β=0 جمله متخاصم حذف می‌شود (ablation «بدون WGAN» → فقط NLL)."""
    adv = -critic(fake).mean()
    pred = gaussian_nll(mu, sigma, target) if pred_loss == "nll" else quantile_loss(mu, sigma, target, quantiles)
    return adv_weight * adv + alpha * pred, adv.detach(), pred.detach()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # تست سریع شکل‌ها: B=4، T_in=60، T_out=12، F=4
    B, T_in, T_out, F = 4, 60, 12, 4
    gen = GeneratorTransformer(n_features=F, t_out=T_out, d_model=128, nhead=8)
    crit = WGANCritic(n_features=F, window_len=T_out)
    x = torch.rand(B, T_in, F)
    y = torch.rand(B, T_out, F)
    mu, sg = gen(x)
    fake = gen.sample(mu, sg)
    print("mu", tuple(mu.shape), "| sigma", tuple(sg.shape))
    print("critic(real)", tuple(crit(y).shape), "| critic(fake)", tuple(crit(fake).shape))
    ld = critic_loss(crit, y, fake)
    lg, adv, prd = generator_loss(crit, fake, mu, sg, y)
    ld.backward(retain_graph=True); lg.backward()
    print(f"critic_loss={ld.item():.4f} | gen_loss={lg.item():.4f} (adv={adv.item():.4f}, pred={prd.item():.4f})")
    print(f"params: generator={count_parameters(gen):,} critic={count_parameters(crit):,}")

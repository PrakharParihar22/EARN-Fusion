"""Three-branch EARN-Fusion neural architecture with counterfactual consistency support.

Architecture Summary & Tensor Shapes:
    Input batch size B:
    - Branch A (Financial Text):
        x_txt_emb : (B, D_txt)     [FinBERT 768-d embedding]
        x_txt_meta: (B, 4)         [FinBERT 3-class sentiment + has_news indicator]
        -> z_txt  : (B, d_model)
    - Branch B (Market Behaviour):
        x_mkt_seq : (B, T=20, F=4) [20 trading days prior to prediction cutoff]
        x_mkt_tab : (B, D_mkt_tab) [Pre-event momentum, excess momentum, vol, volume ratio, regime]
        -> z_mkt  : (B, d_model)
    - Branch C (EARN — Expectation-Aware Reasoning Network):
        x_exp     : (B, D_exp)     [PIT seasonal/trailing expectation proxies & consensus slot]
        x_rep     : (B, D_rep)     [Reported earnings / immediate reaction (0 in pre-announcement mode)]
        x_ctx     : (B, D_ctx)     [Historical earnings move volatility, session, staleness, news counts, avail flags]
        -> z_earn : (B, d_model)
    - Fusion Layer (Gated Multimodal Residual Fusion):
        g         : (B, num_active_branches) normalized modality weights
        z_fused   : (B, d_model)
        logits    : (B,)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BranchA_TextEncoder(nn.Module):
    """Encodes precomputed FinBERT contextual embeddings and sentiment/coverage flags."""

    def __init__(self, text_dim: int = 768, meta_dim: int = 4, d_model: int = 64, dropout: float = 0.30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(text_dim + meta_dim, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Dropout(dropout),
            nn.Linear(128, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

    def forward(self, x_txt_emb: torch.Tensor, x_txt_meta: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x_txt_emb, x_txt_meta], dim=-1))


class BranchB_MarketLSTM(nn.Module):
    """Encodes 20-day pre-event OHLCV/market sequences via LSTM combined with tabular regime features."""

    def __init__(
        self,
        seq_dim: int = 4,
        tab_dim: int = 12,
        lstm_hidden: int = 48,
        d_model: int = 64,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=seq_dim,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.seq_norm = nn.LayerNorm(lstm_hidden)
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, 32),
            nn.GELU(),
            nn.LayerNorm(32),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(lstm_hidden + 32, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x_mkt_seq: torch.Tensor, x_mkt_tab: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x_mkt_seq)
        h_seq = self.seq_norm(h_n[-1])
        h_tab = self.tab_proj(x_mkt_tab)
        return self.out_proj(torch.cat([h_seq, h_tab], dim=-1))


class BranchC_EARNModule(nn.Module):
    """Expectation-Aware Reasoning Network (EARN).

    Mathematical formulation:
        h_exp = phi_exp(x_exp)
        h_rep = phi_rep(x_rep)                               (zeroed when rep_avail == 0)
        delta_surp = (h_rep - h_exp) * rep_avail             (signed expectation surprise latent)
        z_surp = phi_surp([delta_surp, |delta_surp|, h_rep * rep_avail]) * rep_avail
        z_hist = phi_hist(x_ctx)
        z_earn = LayerNorm(GELU(W_e [h_exp, z_surp, z_hist] + b_e))
    """

    def __init__(self, exp_dim: int = 7, rep_dim: int = 3, ctx_dim: int = 6, d_model: int = 64, dropout: float = 0.30):
        super().__init__()
        self.exp_encoder = nn.Sequential(
            nn.Linear(exp_dim, 32),
            nn.GELU(),
            nn.LayerNorm(32),
            nn.Dropout(dropout),
        )
        self.rep_encoder = nn.Sequential(
            nn.Linear(rep_dim, 32),
            nn.GELU(),
            nn.LayerNorm(32),
        )
        self.surp_encoder = nn.Sequential(
            nn.Linear(32 * 3, 32),
            nn.GELU(),
            nn.LayerNorm(32),
            nn.Dropout(dropout),
        )
        self.ctx_encoder = nn.Sequential(
            nn.Linear(ctx_dim, 32),
            nn.GELU(),
            nn.LayerNorm(32),
            nn.Dropout(dropout),
        )
        self.reason_head = nn.Sequential(
            nn.Linear(32 * 3, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

    def forward(
        self,
        x_exp: torch.Tensor,
        x_rep: torch.Tensor,
        rep_avail: torch.Tensor,
        x_ctx: torch.Tensor,
    ) -> torch.Tensor:
        h_exp = self.exp_encoder(x_exp)
        h_rep = self.rep_encoder(x_rep) * rep_avail
        delta_surp = (h_rep - h_exp) * rep_avail
        z_surp = self.surp_encoder(torch.cat([delta_surp, torch.abs(delta_surp), h_rep], dim=-1)) * rep_avail
        z_hist = self.ctx_encoder(x_ctx)
        return self.reason_head(torch.cat([h_exp, z_surp, z_hist], dim=-1))


class EARNFusionClassifier(nn.Module):
    """Unified configurable multimodal classifier supporting all single-branch,
    2-branch, 3-branch concatenation, and modality-gated EARN-Fusion variants.
    """

    def __init__(
        self,
        use_text: bool = True,
        use_market: bool = True,
        use_earn: bool = True,
        fusion_mode: str = "gated",
        text_dim: int = 768,
        txt_meta_dim: int = 4,
        seq_dim: int = 4,
        mkt_tab_dim: int = 12,
        exp_dim: int = 7,
        rep_dim: int = 3,
        ctx_dim: int = 6,
        d_model: int = 64,
        dropout: float = 0.30,
    ):
        super().__init__()
        if not (use_text or use_market or use_earn):
            raise ValueError("At least one branch must be active.")
        if fusion_mode not in {"gated", "concat"}:
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")

        self.use_text = use_text
        self.use_market = use_market
        self.use_earn = use_earn
        self.fusion_mode = fusion_mode
        self.d_model = d_model

        self.branch_a = BranchA_TextEncoder(text_dim, txt_meta_dim, d_model, dropout) if use_text else None
        self.branch_b = BranchB_MarketLSTM(seq_dim, mkt_tab_dim, lstm_hidden=48, d_model=d_model, dropout=dropout) if use_market else None
        self.branch_c = BranchC_EARNModule(exp_dim, rep_dim, ctx_dim, d_model, dropout) if use_earn else None

        n_active = int(use_text) + int(use_market) + int(use_earn)
        self.n_active = n_active

        if n_active == 1 or fusion_mode == "concat":
            self.gate_net = None
            in_fuse = d_model * n_active
            self.head = nn.Sequential(
                nn.Linear(in_fuse, d_model),
                nn.GELU(),
                nn.LayerNorm(d_model),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )
        else:
            in_fuse = d_model * n_active
            self.gate_net = nn.Linear(in_fuse, n_active)
            self.inter_net = nn.Sequential(
                nn.Linear(in_fuse, d_model),
                nn.GELU(),
                nn.LayerNorm(d_model),
                nn.Dropout(dropout),
            )
            self.head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 1),
            )

    def forward(
        self,
        x_txt_emb: torch.Tensor,
        x_txt_meta: torch.Tensor,
        x_mkt_seq: torch.Tensor,
        x_mkt_tab: torch.Tensor,
        x_exp: torch.Tensor,
        x_rep: torch.Tensor,
        rep_avail: torch.Tensor,
        x_ctx: torch.Tensor,
        return_details: bool = False,
    ):
        latents = []
        if self.branch_a is not None:
            latents.append(self.branch_a(x_txt_emb, x_txt_meta))
        if self.branch_b is not None:
            latents.append(self.branch_b(x_mkt_seq, x_mkt_tab))
        if self.branch_c is not None:
            latents.append(self.branch_c(x_exp, x_rep, rep_avail, x_ctx))

        concat_z = torch.cat(latents, dim=-1)
        gates = None
        if self.gate_net is None:
            logits = self.head(concat_z).squeeze(-1)
        else:
            gates = F.softmax(self.gate_net(concat_z), dim=-1)  # (B, n_active)
            stacked = torch.stack(latents, dim=1)               # (B, n_active, d_model)
            gated_sum = torch.sum(gates.unsqueeze(-1) * stacked, dim=1)
            z_fused = gated_sum + 0.5 * self.inter_net(concat_z)
            logits = self.head(z_fused).squeeze(-1)

        if return_details:
            return logits, gates
        return logits


def counterfactual_consistency_loss(logits_orig: torch.Tensor, logits_cf: torch.Tensor) -> torch.Tensor:
    """Symmetric KL divergence + logit L2 penalty between original and paraphrase-perturbed inputs."""
    p = torch.sigmoid(logits_orig).clamp(1e-6, 1.0 - 1e-6)
    q = torch.sigmoid(logits_cf).clamp(1e-6, 1.0 - 1e-6)
    kl_pq = p * torch.log(p / q) + (1.0 - p) * torch.log((1.0 - p) / (1.0 - q))
    kl_qp = q * torch.log(q / p) + (1.0 - q) * torch.log((1.0 - q) / (1.0 - p))
    sym_kl = 0.5 * torch.mean(kl_pq + kl_qp)
    logit_mse = F.mse_loss(logits_orig, logits_cf)
    return sym_kl + 0.25 * logit_mse

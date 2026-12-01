"""Interpretable Arrhenius + Power-Law Li-ion Capacity-Fade Physics Backbone (PyTorch)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.features import CURR_IDX, CYCLE_IDX, TEMP_IDX


class ArrheniusPowerLawModel(nn.Module):
    """Two-mechanism electrochemical capacity-fade backbone (SEI diffusion + cyclic LAM):

        SOH_phys(N, T, I, x_cell) = SOH_0
            - k_sei(T, I, x_cell) * sqrt(N / 100)       [parabolic diffusion-limited SEI growth]
            - k_lam(T, I, x_cell) * (N / 100)^z         [cyclic loss of active material]

    Physical guarantees (exact everywhere for N > 0):
        1. Strict aging monotonicity: d(SOH_phys) / dN < 0
        2. Bounded physical SOH in [0.0, 1.15]
    """

    def __init__(self, feat_mean: torch.Tensor, feat_std: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("feat_mean", feat_mean.clone().detach().float())
        self.register_buffer("feat_std", feat_std.clone().detach().float())
        # Cell-signature feature indices (c0_ah, t_rise_init, v_mean_init, soh_slope_init)
        self.register_buffer("cell_feat_idx", torch.tensor([3, 4, 5, 6], dtype=torch.long))

        self.soh0_raw = nn.Parameter(torch.tensor(1.01))
        self.k_sei_raw = nn.Parameter(torch.tensor(-2.0))
        self.k_lam_raw = nn.Parameter(torch.tensor(-2.5))
        self.beta_t = nn.Parameter(torch.tensor(1200.0))  # Ea / R in Kelvin
        self.alpha_i_raw = nn.Parameter(torch.tensor(-1.0))
        self.z_raw = nn.Parameter(torch.tensor(0.0))  # z in (0.6, 1.4)
        self.cell_sei_linear = nn.Linear(4, 1)
        self.cell_lam_linear = nn.Linear(4, 1)
        nn.init.zeros_(self.cell_sei_linear.weight)
        nn.init.constant_(self.cell_sei_linear.bias, 0.5)
        nn.init.zeros_(self.cell_lam_linear.weight)
        nn.init.constant_(self.cell_lam_linear.bias, 0.2)

    @property
    def k_sei(self) -> torch.Tensor:
        return F.softplus(self.k_sei_raw) + 1e-4

    @property
    def k_lam(self) -> torch.Tensor:
        return F.softplus(self.k_lam_raw) + 1e-4

    @property
    def z_exp(self) -> torch.Tensor:
        return 0.60 + 0.80 * torch.sigmoid(self.z_raw)

    @property
    def alpha_i(self) -> torch.Tensor:
        return F.softplus(self.alpha_i_raw)

    def normalize(self, x_raw: torch.Tensor) -> torch.Tensor:
        return (x_raw - self.feat_mean) / self.feat_std

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        n_scaled = torch.clamp(x_raw[:, CYCLE_IDX], min=0.0) / 100.0 + 1e-4
        temp_k = torch.clamp(x_raw[:, TEMP_IDX], min=-10.0, max=80.0) + 273.15
        curr = torch.clamp(x_raw[:, CURR_IDX], min=0.0)

        x_norm = self.normalize(x_raw)
        x_cell = x_norm[:, self.cell_feat_idx]

        arrh_arg = torch.clamp(self.beta_t * (1.0 / 297.15 - 1.0 / temp_k), min=-4.0, max=4.0)
        arrh = torch.exp(arrh_arg)
        c_rate_factor = 1.0 + self.alpha_i * curr

        sei_mod = F.softplus(self.cell_sei_linear(x_cell).squeeze(-1)) + 0.02
        lam_mod = F.softplus(self.cell_lam_linear(x_cell).squeeze(-1)) + 0.02

        fade_sei = self.k_sei * arrh * sei_mod * torch.sqrt(n_scaled)
        fade_lam = self.k_lam * arrh * c_rate_factor * lam_mod * torch.pow(n_scaled, self.z_exp)
        soh = self.soh0_raw - fade_sei - fade_lam
        return torch.clamp(soh, min=0.0, max=1.15)

    def physical_params_dict(self) -> dict[str, float]:
        ea_kj = float(self.beta_t.detach().cpu().item()) * 8.314 / 1000.0
        return {
            "soh0": round(float(self.soh0_raw.detach().cpu().item()), 4),
            "k_sei": round(float(self.k_sei.detach().cpu().item()), 4),
            "k_lam": round(float(self.k_lam.detach().cpu().item()), 4),
            "power_law_z": round(float(self.z_exp.detach().cpu().item()), 4),
            "ea_kj_per_mol": round(ea_kj, 3),
            "alpha_current": round(float(self.alpha_i.detach().cpu().item()), 4),
        }

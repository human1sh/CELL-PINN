"""Hybrid Physics-Constrained Battery Digital Twin (CELL-PINN) with Future-Cycle Collocation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.data.features import CYCLE_IDX
from src.models.physics_fade import ArrheniusPowerLawModel


class CellPINN(nn.Module):
    """Arrhenius + Power-Law Capacity-Fade Backbone + Bounded Residual MLP.

        SOH(x) = clamp(SOH_phys(x) + residual_bound * tanh(MLP_res(x_norm)), 0.0, 1.15)
    """

    def __init__(
        self,
        feat_mean: torch.Tensor,
        feat_std: torch.Tensor,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.05,
        residual_bound: float = 0.12,
    ) -> None:
        super().__init__()
        self.backbone = ArrheniusPowerLawModel(feat_mean, feat_std)
        self.residual_bound = float(residual_bound)

        dims = hidden_dims if hidden_dims is not None else [64, 64, 32]
        in_dim = int(feat_mean.numel())
        layers: list[nn.Module] = []
        for h in dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.SiLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.residual_mlp = nn.Sequential(*layers)

        # Start from pure physics backbone
        nn.init.zeros_(self.residual_mlp[-1].weight)
        nn.init.zeros_(self.residual_mlp[-1].bias)

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        soh_phys = self.backbone(x_raw)
        x_norm = self.backbone.normalize(x_raw)
        res = self.residual_bound * torch.tanh(self.residual_mlp(x_norm).squeeze(-1))
        return torch.clamp(soh_phys + res, min=0.0, max=1.15)


def build_optimizer_param_groups(
    model: nn.Module,
    lr_nn: float,
    lr_phys: float,
    weight_decay: float = 1e-4,
) -> list[dict[str, Any]]:
    """Separate physics backbone parameters from residual MLP weights (dual learning rates)."""
    phys_params, nn_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("residual_mlp.") or name.startswith("net."):
            nn_params.append(p)
        else:
            phys_params.append(p)

    groups: list[dict[str, Any]] = []
    if phys_params:
        groups.append({"params": phys_params, "lr": lr_phys, "weight_decay": 0.0})
    if nn_params:
        groups.append({"params": nn_params, "lr": lr_nn, "weight_decay": weight_decay})
    return groups


def compute_aging_monotonicity_penalty(
    model: nn.Module,
    x_raw: torch.Tensor,
    include_future_collocation: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute forward prediction and autograd aging monotonicity penalty ReLU(dSOH/dN)^2.

    When include_future_collocation=True, also enforces dSOH/dN <= 0 on unlabeled future cycles
    (up to 2.5x the batch cycle range), keeping OOD extrapolation physically monotonic.
    """
    x_req = x_raw.detach().clone().requires_grad_(True)
    y_hat = model(x_req)
    grad_x = torch.autograd.grad(
        outputs=y_hat.sum(), inputs=x_req, create_graph=True, retain_graph=True
    )[0]
    dsoh_dn = grad_x[:, CYCLE_IDX]
    mono_loss = torch.mean(F.relu(dsoh_dn) ** 2)

    if include_future_collocation:
        x_fut = x_raw.detach().clone()
        # Sample future collocation cycles uniformly in [1.0, 2.5] x current cycle (no labels needed)
        scale = 1.0 + 1.5 * torch.rand(len(x_fut), device=x_fut.device)
        x_fut[:, CYCLE_IDX] = x_fut[:, CYCLE_IDX] * scale + 20.0
        x_fut.requires_grad_(True)
        y_fut = model(x_fut)
        g_fut = torch.autograd.grad(
            outputs=y_fut.sum(), inputs=x_fut, create_graph=True, retain_graph=True
        )[0][:, CYCLE_IDX]
        mono_loss = mono_loss + torch.mean(F.relu(g_fut) ** 2)

    return y_hat, mono_loss


def train_torch_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    epochs: int = 220,
    batch_size: int = 256,
    lr_nn: float = 2e-3,
    lr_phys: float = 1e-2,
    weight_decay: float = 1e-4,
    patience: int = 25,
    lam_mono: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Box, MLP, or CellPINN with early stopping on validation MSE."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_ds = TensorDataset(
        torch.from_numpy(x_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.float32)),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    x_val_t = torch.from_numpy(x_val.astype(np.float32))
    y_val_t = torch.from_numpy(y_val.astype(np.float32))

    opt = torch.optim.AdamW(
        build_optimizer_param_groups(model, lr_nn=lr_nn, lr_phys=lr_phys, weight_decay=weight_decay)
    )
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=8)

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for _ in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            opt.zero_grad(set_to_none=True)
            if lam_mono > 0.0:
                y_hat, mono_pen = compute_aging_monotonicity_penalty(model, xb)
                loss = F.mse_loss(y_hat, yb) + lam_mono * mono_pen
            else:
                y_hat = model(xb)
                loss = F.mse_loss(y_hat, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(F.mse_loss(model(x_val_t), y_val_t).item())

        sched.step(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return {"best_val_mse": round(best_val, 6)}


def predict_torch(model: nn.Module, x_raw: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(x_raw.astype(np.float32))).cpu().numpy().astype(np.float32)

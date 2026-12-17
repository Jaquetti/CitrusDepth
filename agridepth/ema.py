#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EMA dos pesos + troca temporária para avaliar os pesos EMA em validação."""

import contextlib
from typing import Dict

import torch
import torch.nn as nn


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone()
            for k, v in model.state_dict().items() if v.dtype.is_floating_point
        }

    @torch.no_grad()
    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            if k in self.shadow and v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def load_shadow(self, shadow: Dict[str, torch.Tensor], device=None):
        for k, v in shadow.items():
            if k in self.shadow:
                self.shadow[k] = v.to(device) if device is not None else v.clone()

    def cpu_state(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.shadow.items()}

    @contextlib.contextmanager
    def applied_to(self, model: nn.Module):
        """
        Carrega os pesos EMA no modelo durante o bloco e restaura os originais na
        saída — inclusive se o bloco lançar exceção. Permite validar os pesos EMA
        sem manter uma segunda cópia do modelo na GPU.
        """
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()
                  if k in self.shadow}
        try:
            model.load_state_dict(
                {k: v.to(next(model.parameters()).device) for k, v in self.shadow.items()},
                strict=False,
            )
            yield model
        finally:
            model.load_state_dict(backup, strict=False)

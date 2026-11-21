"""CUDA Graph wrapper for repeated fixed-shape BPTT training batches."""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import nn


class _ForwardHolder(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self._forward = model.forward

    def forward(
        self, input_spikes: torch.Tensor, dropout_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if dropout_mask is None:
            return self._forward(input_spikes)
        return self._forward(input_spikes, dropout_mask)


class GraphedBPTTModel(nn.Module):
    """Capture a BPTT training batch's forward/backward work for CUDA replay."""

    def __init__(
        self,
        model: nn.Module,
        *,
        train_batch_size: int,
        dropout_mask_enabled: bool = False,
        progress_label: str | None = None,
    ) -> None:
        super().__init__()
        if train_batch_size < 1:
            raise ValueError("train_batch_size must be positive")
        self.inner = model
        self.train_batch_size = int(train_batch_size)
        self.dropout_mask_enabled = bool(dropout_mask_enabled)
        self.progress_label = progress_label
        self._graphs: dict[tuple[int, ...], Any] = {}

    def _capture(self, example: torch.Tensor, dropout_mask: torch.Tensor | None) -> Any:
        if not torch.cuda.is_available() or example.device.type != "cuda":
            raise RuntimeError("CUDA Graph BPTT requires inputs and model on an available CUDA device")
        started = time.perf_counter()
        if self.progress_label:
            print(
                f"[{self.progress_label}] capturing CUDA Graph for "
                f"batch={int(example.shape[0])}, time_steps={int(example.shape[-1])}...",
                flush=True,
            )
        holder = _ForwardHolder(self.inner)
        with torch.enable_grad():
            examples = (example, dropout_mask) if dropout_mask is not None else (example,)
            graph = torch.cuda.make_graphed_callables(holder, examples)
        # Capture performs a warmup backward pass; discard its parameter gradients.
        for parameter in self.inner.parameters():
            parameter.grad = None
        if self.progress_label:
            print(
                f"[{self.progress_label}] CUDA Graph capture complete "
                f"({time.perf_counter() - started:.1f}s)",
                flush=True,
            )
        return graph

    def forward(
        self, input_spikes: torch.Tensor, dropout_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.training:
            return self.inner(input_spikes)
        if self.dropout_mask_enabled != (dropout_mask is not None):
            raise ValueError("CUDA Graph input does not match the configured dropout-mask policy")
        batch_size = int(input_spikes.shape[0])
        if batch_size > self.train_batch_size:
            raise ValueError("Training batch exceeds the configured CUDA Graph batch size")
        shape_key = tuple(int(size) for size in input_spikes.shape[1:])
        graph = self._graphs.get(shape_key)
        if graph is None:
            graph_mask = self._pad(dropout_mask) if dropout_mask is not None else None
            graph = self._capture(self._pad(input_spikes), graph_mask)
            self._graphs[shape_key] = graph
        if batch_size < self.train_batch_size:
            input_spikes = self._pad(input_spikes)
            if dropout_mask is not None:
                dropout_mask = self._pad(dropout_mask)
        if dropout_mask is None:
            return graph(input_spikes)[:batch_size]
        return graph(input_spikes, dropout_mask)[:batch_size]

    def _pad(self, input_spikes: torch.Tensor) -> torch.Tensor:
        padded = input_spikes.new_zeros((self.train_batch_size, *input_spikes.shape[1:]))
        padded[: input_spikes.shape[0]] = input_spikes
        return padded

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self.inner.state_dict(*args, **kwargs)

    def load_state_dict(self, *args: Any, **kwargs: Any) -> Any:
        return self.inner.load_state_dict(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            inner = self.__dict__.get("_modules", {}).get("inner")
            if inner is not None:
                return getattr(inner, name)
            raise

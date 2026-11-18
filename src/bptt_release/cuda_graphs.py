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

    def forward(self, input_spikes: torch.Tensor) -> torch.Tensor:
        return self._forward(input_spikes)


class GraphedBPTTModel(nn.Module):
    """Capture a BPTT training batch's forward/backward work for CUDA replay."""

    def __init__(
        self,
        model: nn.Module,
        *,
        train_batch_size: int,
        progress_label: str | None = None,
    ) -> None:
        super().__init__()
        if train_batch_size < 1:
            raise ValueError("train_batch_size must be positive")
        self.inner = model
        self.train_batch_size = int(train_batch_size)
        self.progress_label = progress_label
        self._graphs: dict[tuple[int, ...], Any] = {}

    def _capture(self, example: torch.Tensor) -> Any:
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
            graph = torch.cuda.make_graphed_callables(holder, (example,))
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

    def forward(self, input_spikes: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return self.inner(input_spikes)
        batch_size = int(input_spikes.shape[0])
        if batch_size > self.train_batch_size:
            raise ValueError("Training batch exceeds the configured CUDA Graph batch size")
        shape_key = tuple(int(size) for size in input_spikes.shape[1:])
        graph = self._graphs.get(shape_key)
        if graph is None:
            graph = self._capture(self._pad(input_spikes))
            self._graphs[shape_key] = graph
        if batch_size < self.train_batch_size:
            input_spikes = self._pad(input_spikes)
        return graph(input_spikes)[:batch_size]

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

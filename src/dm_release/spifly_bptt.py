"""The specialized original Spi-Fly BPTT comparator for the DM experiment."""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .experiment import _dm_batches, seed_everything


class _SurrogateSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        ctx.save_for_backward(value)
        return value.gt(0).to(value.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        value, = ctx.saved_tensors
        lens, gamma, height, scale = 0.5, 0.8, 0.15, 15.0
        gaussian = lambda x, sigma: torch.exp(-(x * x) / (2 * sigma * sigma)) / (math.sqrt(2 * math.pi) * sigma)
        shape = gaussian(value, lens) * (1.0 + height)
        shape -= gaussian(value - lens, scale * lens) * height
        shape -= gaussian(value + lens, scale * lens) * height
        return grad_output * shape * gamma


_spike = _SurrogateSpike.apply


class SpyFlyBPTT(nn.Module):
    """Faithful minimal port of the legacy FlyModel_snn BPTT path."""

    def __init__(self, n_inputs: int, n_hidden: int, n_outputs: int, seed: int, config: dict[str, Any], device):
        super().__init__()
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.n_outputs = n_outputs
        self.decay = float(config["decay_neu"])
        self.noise = float(config["noise_level"])
        self.hidden_inhibition_factor = float(config["hidden_inhibition_factor"])
        self.device = torch.device(device)
        self.i2h = nn.Linear(n_inputs, n_hidden, bias=False)
        self.h2o = nn.Linear(n_hidden, n_outputs, bias=False)
        self.thr_i = nn.Parameter(torch.full((n_inputs,), float(config["input_threshold"])))
        self.thr_h = nn.Parameter(torch.full((n_hidden,), float(config["hidden_threshold"])))
        self.thr_o = nn.Parameter(torch.full((n_outputs,), float(config["output_threshold"])))
        nn.init.xavier_uniform_(self.i2h.weight)
        nn.init.xavier_uniform_(self.h2o.weight)
        self.h2h = nn.Linear(n_hidden, n_hidden, bias=False)
        self.o2o = nn.Linear(n_outputs, n_outputs, bias=False)
        random = np.random.RandomState(int(seed))
        sparse = np.zeros((n_hidden, n_inputs), dtype=np.float32)
        probability = float(config["input_connection_probability"])
        counts = random.binomial(n_inputs - 1, probability, size=n_hidden) + 1
        for hidden_index, count in enumerate(counts):
            chosen = random.choice(n_inputs, int(count), replace=False)
            sparse[hidden_index, chosen] = random.uniform(
                float(config["input_weight_min"]), float(config["input_weight_max"]), size=int(count)
            )
        with torch.no_grad():
            self.i2h.weight.copy_(torch.as_tensor(sparse))
            self.h2h.weight.zero_()
            self.o2o.weight.zero_()
        self.to(device)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return summed output spikes for [batch, receptor, time] traces."""
        batch, n_inputs, time_steps = inputs.shape
        if n_inputs != self.n_inputs:
            raise ValueError("BPTT input channel count changed")
        input_mem = inputs.new_zeros((batch, self.n_inputs))
        hidden_mem = inputs.new_zeros((batch, self.n_hidden))
        output_mem = inputs.new_zeros((batch, self.n_outputs))
        hidden_spikes = output_spikes = None
        output_count = inputs.new_zeros((batch, self.n_outputs))
        threshold_i = self.thr_i.unsqueeze(0)
        threshold_h = self.thr_h.unsqueeze(0)
        threshold_o = self.thr_o.unsqueeze(0)
        for time_index in range(time_steps):
            current = inputs[:, :, time_index]
            input_mem = self.decay * input_mem + current + torch.randn_like(current) * self.noise
            input_spikes = _spike(input_mem - threshold_i)
            input_mem = torch.clamp_min(input_mem * (1.0 - input_spikes), 0.0)

            hidden_current = self.i2h(input_spikes)
            if hidden_spikes is not None and self.hidden_inhibition_factor:
                hidden_current = hidden_current + self.h2h(hidden_spikes)
            hidden_mem = self.decay * hidden_mem + hidden_current + torch.randn_like(hidden_current) * self.noise
            hidden_spikes = _spike(hidden_mem - threshold_h)
            hidden_mem = torch.clamp_min(hidden_mem * (1.0 - hidden_spikes), 0.0)

            output_current = self.h2o(hidden_spikes)
            if output_spikes is not None:
                output_current = output_current + self.o2o(output_spikes)
            output_mem = self.decay * output_mem + output_current + torch.randn_like(output_current) * self.noise
            output_spikes = _spike(output_mem - threshold_o)
            output_mem = torch.clamp_min(output_mem * (1.0 - output_spikes), 0.0)
            output_count = output_count + output_spikes
        return output_count


def _accuracy(model, traces, targets, batches, amp, device, *, grad_enabled=False):
    correct = total = 0
    context = torch.enable_grad() if grad_enabled else torch.inference_mode()
    with context:
        for rows in batches:
            indices = torch.as_tensor(rows, dtype=torch.long, device=device)
            values = traces[indices] * -float(amp)
            labels = targets[indices]
            output = model(values)
            correct += int((output.argmax(dim=1) == labels).sum().item())
            total += len(rows)
    return correct / total


def train_spifly_bptt(
    dataset, *, seed: int, config: dict[str, Any], device="cpu",
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    seed_everything(seed)
    device = torch.device(device)
    traces = torch.as_tensor(dataset.traces, dtype=torch.float32, device=device)
    targets = torch.as_tensor(dataset.targets, dtype=torch.long, device=device)
    train_batches, validation_batches, test_batches = _dm_batches(dataset, seed)
    test_once = [np.concatenate(test_batches)]
    model = SpyFlyBPTT(
        dataset.traces.shape[1], int(config["hidden_dim"]), len(dataset.class_names),
        seed, config, device,
    )
    optimizer = torch.optim.Adam(
        [model.i2h.weight, model.h2o.weight],
        lr=float(config["learning_rate"]),
        betas=(float(config["optimizer_beta1"]), float(config["optimizer_beta2"])),
        eps=float(config["optimizer_epsilon"]),
    )
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" and device.index is not None else []):
        initial_test = _accuracy(model, traces, targets, test_once, config["input_amplitude"], device)

    train_curve, validation_curve, test_curve, presentation_curve = [], [], [], []
    epochs = int(config["epochs"])
    for epoch_index in range(epochs):
        epoch_started = time.perf_counter()
        correct = total = 0
        for rows in train_batches:
            indices = torch.as_tensor(rows, dtype=torch.long, device=device)
            labels = targets[indices]
            inputs = traces[indices] * -float(config["input_amplitude"])
            optimizer.zero_grad(set_to_none=True)
            output = model(inputs)
            loss = F.cross_entropy(output, labels)
            loss.backward()
            optimizer.step()
            correct += int((output.detach().argmax(dim=1) == labels).sum().item())
            total += len(rows)
            with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" and device.index is not None else []):
                presentation_curve.append(_accuracy(model, traces, targets, test_once, config["input_amplitude"], device))
        train_curve.append(correct / total)
        validation_curve.append(_accuracy(model, traces, targets, validation_batches, config["input_amplitude"], device))
        test_curve.append(_accuracy(model, traces, targets, test_batches, config["input_amplitude"], device))
        if progress_callback is not None:
            progress_callback({
                "epoch": epoch_index + 1,
                "epochs": epochs,
                "train_accuracy": train_curve[-1],
                "validation_accuracy": validation_curve[-1],
                "test_accuracy": test_curve[-1],
                "elapsed_seconds": time.perf_counter() - epoch_started,
            })
    return {
        "seed": int(seed),
        "config": config,
        "protocol": "DM-specific original Spi-Fly FlyModel_snn BPTT comparison",
        "initial_test_accuracy": initial_test,
        "train": train_curve,
        "validation": validation_curve,
        "test": test_curve,
        "test_presentations": presentation_curve,
    }

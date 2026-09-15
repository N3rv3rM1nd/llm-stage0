"""Shape / parameter inspection helpers used by the Stage 0 scripts."""

from __future__ import annotations

import torch
import torch.nn as nn


def fmt_shape(shape) -> str:
    if isinstance(shape, torch.Size):
        return "(" + ", ".join(str(d) for d in shape) + ")"
    if isinstance(shape, (tuple, list)):
        return "(" + ", ".join(str(d) for d in shape) + ")"
    return str(shape)


def count_params(module: nn.Module, trainable_only: bool = False) -> int:
    total = 0
    for p in module.parameters():
        if trainable_only and not p.requires_grad:
            continue
        total += p.numel()
    return total


def human_count(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.2f}M"
    if n >= 1_000:
        return f"{n / 1e3:.2f}K"
    return str(n)


def print_kv(title: str, value, width: int = 26) -> None:
    print(f"  {title:<{width}} = {value}")


def state_dict_rows(model: nn.Module, keys: list[str] | None = None) -> list[tuple[str, tuple, int]]:
    rows = []
    sd = model.state_dict()
    for name in keys if keys is not None else sd.keys():
        if name not in sd:
            rows.append((name, None, 0))
            continue
        t = sd[name]
        rows.append((name, tuple(t.shape), t.numel()))
    return rows


def print_state_dict(model: nn.Module, keys: list[str] | None = None, indent: str = "  ") -> None:
    for name, shape, n in state_dict_rows(model, keys):
        if shape is None:
            print(f"{indent}{name:<58} <absent>")
        else:
            print(f"{indent}{name:<58} {fmt_shape(shape):<20} {human_count(n):>9}")


def named_trainable_rows(module: nn.Module, max_rows: int | None = None):
    rows = []
    for name, p in module.named_parameters():
        rows.append((name, tuple(p.shape), p.numel(), type(module).__name__))
        if max_rows is not None and len(rows) >= max_rows:
            break
    return rows


class ShapeTracer:
    """Context manager registering forward hooks that record in/out shapes."""

    def __init__(self, module: nn.Module, types: tuple = (nn.Linear, nn.Embedding), max_depth: int | None = None):
        self.module = module
        self.types = types
        self.max_depth = max_depth
        self.records: list[tuple[str, str, tuple, tuple]] = []
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def _hook(self, name: str, mod: nn.Module):
        def fn(_mod, inputs, output):
            in_shape = tuple(inputs[0].shape) if inputs and torch.is_tensor(inputs[0]) else ()
            out_shape = tuple(output.shape) if torch.is_tensor(output) else ()
            self.records.append((name, type(mod).__name__, in_shape, out_shape))

        return fn

    def __enter__(self):
        for name, mod in self.module.named_modules():
            if not isinstance(mod, self.types):
                continue
            if self.max_depth is not None and name.count(".") > self.max_depth:
                continue
            if name == "":
                continue
            self._handles.append(mod.register_forward_hook(self._hook(name, mod)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False

    def print(self, indent: str = "  ") -> None:
        for name, cls, in_shape, out_shape in self.records:
            print(f"{indent}{name:<62} {cls:<12} {fmt_shape(in_shape):>22} -> {fmt_shape(out_shape)}")


def access(model: nn.Module, path: str, default=None):
    """getattr chain, e.g. access(model, "model.layers.0.self_attn.q_proj")."""
    cur = model
    for part in path.split("."):
        if cur is None:
            return default
        if isinstance(cur, (list, nn.ModuleList)) or (hasattr(cur, "__len__") and not isinstance(cur, nn.Module)):
            try:
                cur = cur[int(part)]
            except (IndexError, ValueError):
                return default
            continue
        cur = getattr(cur, part, None)
    return cur if cur is not None else default

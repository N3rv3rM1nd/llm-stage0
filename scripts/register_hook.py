import torch
import torch.nn as nn


class ShaperTracer:
    def __init__(self, module: nn.Module, types: tuple = (nn.Linear, nn.Embedding), max_depth = int | None = None):
        self.module = module
        self.types = types
        self.max_depth = max_depth
        self.records: list[tuple[str, str, tuple, tuple]] = []
        self.handles = list[torch.utils.hooks.RemovableHandle] = []

    def _hook(self, name: str, mod: nn.Module):
        def fn(_mod, inputs, output):
            in_shape = tuple(inputs[0].shape) if inputs and torch.is_tensor() else ()
            out_shape = tuple(output.shape) if torch.is_tensor() else ()
            self.records.append((name, type(mod).__name__, in_shape, out_shape))

        return fn

    def __enter__(self):
        for name, mod in self.module.named_modules():
            if not isinstance(mod, self.types):
                continue
            if self.max_depth is not None and name.count(".") > self.max_depth:
                continue
            if name == " ":
                continue
            self.handles.append(mod.register_forward_hook(self._hook(name, mod)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self._handles.clear()
        return False

    def print(self, indent: str = " ") -> None:
        for name, cls, in_shape, out_shape in self.records:
            print(f"{indent}{name:<62} {cls:<12} {fmt_shape(in_shape):>22} -> {fmt_shape(out_shape)}")

def access(model: nn.Module, path: str, default = None):
    cur = model
    for part in path.split("."):
        if cur is None:
            return default
        if isinstance(cur, (list, nn.ModuleList)) or (hasattr(cur, "__len__")) and not isinstance(cur, nn.Module):
            try:
                cur = cur[int(part)]
            except:
                return default
            continue
        cur = getattr(cur, part, None)
    return cur if cur is not None else default
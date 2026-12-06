"""
device_utils.py — single place that picks the compute device and dtype, so every
script runs on Intel XPU (Arc), CUDA, or CPU without edits.

Order of preference: CUDA -> XPU (Intel Arc) -> CPU.

On older Intel stacks the `intel_extension_for_pytorch` import is what registers
the 'xpu' backend; on PyTorch >= 2.5 native torch.xpu works without it. We try
the import and ignore failure, so both setups work.
"""
try:  # needed on some Intel stacks to expose torch.xpu; harmless otherwise
    import intel_extension_for_pytorch as _ipex  # noqa: F401
except Exception:
    pass

import torch


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def get_dtype(device=None):
    device = device or get_device()
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "xpu":
        return torch.bfloat16          # Intel Arc supports bf16
    return torch.float32               # CPU


def to_device(model, device=None):
    return model.to(device or get_device())


def device_report():
    d = get_device()
    name = d
    try:
        if d == "cuda":
            name = torch.cuda.get_device_name(0)
        elif d == "xpu":
            name = torch.xpu.get_device_name(0)
    except Exception:
        pass
    return f"device={d} ({name}), dtype={get_dtype(d)}"

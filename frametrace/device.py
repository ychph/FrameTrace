"""Compute backend abstraction with GPU (CUDA) and CPU fallback paths."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ComputeBackend:
    """Resolved execution device and capability metadata."""

    requested: str
    active: str  # "cuda" or "cpu"
    device_name: str
    cuda_available: bool
    note: str = ""


def resolve_backend(requested: str = "auto") -> ComputeBackend:
    """Resolve the active compute backend ('auto', 'cuda', or 'cpu')."""
    req = (requested or "auto").strip().lower()
    if req not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"Unsupported device mode: {requested!r}. Expected 'auto', 'cuda', or 'cpu'.")

    cuda_ok = bool(torch is not None and torch.cuda.is_available())
    if req == "cpu":
        return ComputeBackend(
            requested=req,
            active="cpu",
            device_name="CPU (NumPy / OpenCV / ONNX)",
            cuda_available=cuda_ok,
            note="强制使用 CPU 兼容路径",
        )

    if cuda_ok:
        gpu_name = torch.cuda.get_device_name(0)  # type: ignore[union-attr]
        return ComputeBackend(
            requested=req,
            active="cuda",
            device_name=f"CUDA ({gpu_name})",
            cuda_available=True,
            note="已启用 PyTorch CUDA 张量加速",
        )

    if req == "cuda":
        return ComputeBackend(
            requested=req,
            active="cpu",
            device_name="CPU (CUDA 不可用，已自动回退)",
            cuda_available=False,
            note="当前环境的 PyTorch 未启用 CUDA，已自动回退至 CPU 路径；安装 CUDA 版 PyTorch 即可开启 GPU 加速",
        )

    return ComputeBackend(
        requested=req,
        active="cpu",
        device_name="CPU (NumPy / OpenCV / ONNX)",
        cuda_available=False,
        note="未检测到可用 CUDA 运行时，自动运行 CPU 路径",
    )


def cosine_similarity_matrix(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    backend: ComputeBackend,
) -> np.ndarray:
    """Compute pairwise cosine similarity matrix (Na x Nb) on CUDA or CPU."""
    if mat_a.size == 0 or mat_b.size == 0:
        return np.zeros((len(mat_a), len(mat_b)), dtype=np.float32)

    a = np.asarray(mat_a, dtype=np.float32)
    b = np.asarray(mat_b, dtype=np.float32)

    if backend.active == "cuda" and torch is not None and torch.cuda.is_available():
        ta = torch.from_numpy(a).to("cuda")
        tb = torch.from_numpy(b).to("cuda")
        ta = ta / (torch.linalg.norm(ta, dim=1, keepdim=True) + 1e-8)
        tb = tb / (torch.linalg.norm(tb, dim=1, keepdim=True) + 1e-8)
        sim = torch.matmul(ta, tb.T)
        return sim.detach().cpu().numpy().astype(np.float32)

    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return (a_norm @ b_norm.T).astype(np.float32)

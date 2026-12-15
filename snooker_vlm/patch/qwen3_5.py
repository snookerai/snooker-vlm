import torch
from torch import nn

from .sgl_conv import Conv3dLayer


class Qwen3_5MoeVisionPatchEmbed(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = Conv3dLayer(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states


class Qwen3_5VisionPatchEmbed(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = Conv3dLayer(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states


def apply_torch29_qwen3_5_conv3d_patch(rebind_torch_conv3d: bool = True) -> bool:
    """Swap Qwen3.5 vision Conv3d for the unfold+linear ``Conv3dLayer`` rewrite.

    torch 2.9.x ships a broken cuDNN Conv3d op that hits the Qwen3.5 vision
    patch-embed path (https://github.com/pytorch/pytorch/issues/168167). The
    rewrite is mathematically equivalent (kernel == stride, no padding) but
    avoids the broken op. Guard strictly to 2.9.x so other torch versions keep
    the native ops. Idempotent; must be called BEFORE the HF model is built so
    the patch-embed modules are constructed with the replacement.

    ``rebind_torch_conv3d`` also points ``torch.nn.Conv3d`` at ``Conv3dLayer`` as
    a belt-and-suspenders catch for any other Conv3d. Pass ``False`` when the
    caller must keep the model free of ``torch.nn.Conv3d`` instances (e.g. the
    vendored LLaMA-Factory loader runs an ``isinstance(m, torch.nn.Conv3d)``
    guard that would otherwise mis-fire on the rewritten patch-embed); the
    class swap alone already routes the only Conv3d through ``Conv3dLayer``.

    Returns ``True`` when the patch was installed, ``False`` when skipped because
    the running torch is not 2.9.x.
    """
    torch_major_minor = tuple(int(x) for x in torch.__version__.split("+", 1)[0].split(".")[:2])
    if torch_major_minor != (2, 9):
        return False

    if rebind_torch_conv3d:
        torch.nn.modules.conv.Conv3d = Conv3dLayer
        torch.nn.modules.Conv3d = Conv3dLayer
        torch.nn.Conv3d = Conv3dLayer

    import transformers

    transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5VisionPatchEmbed = Qwen3_5VisionPatchEmbed
    transformers.models.qwen3_5_moe.modeling_qwen3_5_moe.Qwen3_5MoeVisionPatchEmbed = Qwen3_5MoeVisionPatchEmbed
    return True

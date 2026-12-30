import torch
from torch import nn


class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    @torch.compile
    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x

    @torch.compile
    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        
        orig_dtype = x.dtype
        x = x.float().add_(residual.float())        # 1. 先把残差加回来！
        residual = x.to(orig_dtype)                 # 2. 保存相加后的结果作为新残差
        var = x.pow(2).mean(dim=-1, keepdim=True)   # 3. 紧接着立刻算 RMSNorm
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x, residual



    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        
        # 传 1 个参数：只做 RMSNorm，不加
        if residual is None:
            return self.rms_forward(x)
        
        # 传 2 个参数：先加，再做 RMSNorm！
        else:
            return self.add_rms_forward(x, residual)

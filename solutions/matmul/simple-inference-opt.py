import torch
import torch.nn as nn

_addmm = torch.addmm
_mm = torch.mm
_Linear = nn.Linear


# input, model, and output are on the GPU
def solve(input: torch.Tensor, model: nn.Module, output: torch.Tensor):
    if type(model) is _Linear and input.ndim == 2:
        bias = model.bias
        if bias is not None:
            _addmm(bias.data, input.data, model.weight.data.t(), out=output)
        else:
            _mm(input.data, model.weight.data.t(), out=output)
        return
    with torch.no_grad():
        output.copy_(model(input))

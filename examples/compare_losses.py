"""Compare two MSE targets at one shared model output without a reference."""

import json

import torch

from grad_delta import audit


torch.manual_seed(23)
model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3))
inputs = torch.randn(2, 4)
output = model(inputs)
target_a = torch.randn_like(output)
target_b = target_a + 1e-5 * torch.randn_like(output)
loss_a = torch.nn.functional.mse_loss(output, target_a)
loss_b = torch.nn.functional.mse_loss(output, target_b)
seed_a = torch.autograd.grad(loss_a, output, retain_graph=True)[0]
seed_b = torch.autograd.grad(loss_b, output, retain_graph=True)[0]

# This analytic expression uses the *stored* FP32 target values, promoted
# before subtraction. It cannot restore any target bits lost before storage.
delta_seed = 2.0 * (target_b.double() - target_a.double()) / output.numel()
result = audit(
    output, dict(model.named_parameters()), seed_a, seed_b,
    delta_seed=delta_seed, loss_a=loss_a, loss_b=loss_b,
)
print(json.dumps(result.report, ensure_ascii=False, indent=2, allow_nan=False))

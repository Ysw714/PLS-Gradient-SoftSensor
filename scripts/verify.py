"""Offline verification: checkpoint replay and gradient identities; no optimizer steps."""

import sys, json, hashlib
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import model, infer
from src.regularization import sensitivity
from src.external import QRModel, correlations, qr_penalty, gdro_loss
from src.objectives import robust_loss
from replay_results import replay

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
# 仅加载已有检查点；下面的 backward 检查梯度，不执行优化器更新。
m = model(43)
m.load_state_dict(
    torch.load(ROOT / "fixtures/pls_seed43.pt", map_location="cpu", weights_only=True)
)
with np.load(ROOT / "fixtures/replay.npz") as z:
    x = torch.tensor(z["x"])
    expected = z["prediction"]
pred = infer(m, x)
np.testing.assert_allclose(pred, expected, atol=1e-6, rtol=0)
with np.load(ROOT / "fixtures/basis.npz") as z:
    q = torch.tensor(z["quality"])
torch.testing.assert_close(q.T @ q, torch.eye(8), atol=1e-6, rtol=1e-6)
xx = x.clone().requires_grad_(True)
g = torch.autograd.grad(m(xx).sum(), xx, create_graph=True)[0]
assert g[:, :-7].abs().max().item() == 0
gg = g[:, -7:].reshape(len(x), 231)
r = gg - (gg @ q) @ q.T
actual = sensitivity(m, xx, q)
alt = (gg.square().sum(1) - (gg @ q).square().sum(1)).mean() / 223
torch.testing.assert_close(actual, alt, atol=1e-7, rtol=1e-5)
actual.backward()
assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
# Direct algebraic controls for the external adaptations; no fitting.
errors = torch.linspace(0.01, 0.8, 126, requires_grad=True)
groups = torch.arange(3).repeat_interleave(42)
alpha = torch.full((3,), -np.log(3))
a, aa = gdro_loss(errors, groups, alpha, 1.0, 0.01)
b, bb, *_ = robust_loss(
    errors, groups, alpha, "2D_GDRO", 0.01, torch.full((3,), 11725.0)
)
torch.testing.assert_close(a, b)
torch.testing.assert_close(aa, bb)
torch.testing.assert_close(
    torch.autograd.grad(a, errors, retain_graph=True)[0],
    torch.autograd.grad(b, errors)[0],
)
rho = correlations(
    np.array([[1.0, 4.0, 1.0], [2.0, 3.0, 1.0], [3.0, 2.0, 1.0], [4.0, 1.0, 1.0]]),
    np.arange(4.0),
)
np.testing.assert_allclose(rho, [1.0, -1.0, 0.0], atol=1e-7)
qr = QRModel()
qr(x[:, -7:].reshape(len(x), 231).clone()).square().mean().backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in qr.parameters())
torch.testing.assert_close(
    qr_penalty(torch.ones(2, 3), torch.tensor(rho), 0.1), torch.tensor(0.3)
)
manifest = ROOT / "FILES_SHA256.json"
if manifest.exists():
    for f, h in json.loads(manifest.read_text(encoding="utf-8")).items():
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f
report = replay(ROOT / "output")
v = {
    "passed": True,
    "saved_result_checks": report["checks"],
    "synthetic_checkpoint_windows": len(x),
    "max_prediction_abs_difference": float(np.max(np.abs(pred - expected))),
    "orthogonality": True,
    "receptive_field_7": True,
    "gradient_projection_identity": True,
    "finite_parameter_gradients": True,
    "GDRO_loss_and_gradient_equivalence": True,
    "QR_spearman_and_penalty": True,
    "optimizer_steps": 0,
    "new_training_runs": 0,
    "raw_RData_to_full_training_tested": False,
}
(ROOT / "output/verification.json").write_text(json.dumps(v, indent=2))
print(json.dumps(v, indent=2))

import torch

from mammoflow_xview import CrossViewScorer, FrozenConsistencyLoss
from mammoflow_xview.loss import prepare_generated_mammogram


def test_frozen_scorer_passes_gradients_to_images():
    scorer = CrossViewScorer(width=8)
    loss_fn = FrozenConsistencyLoss(scorer)
    cc = torch.randn(2, 1, 64, 64, requires_grad=True)
    mlo = torch.randn(2, 1, 64, 64, requires_grad=True)
    loss = loss_fn(cc, mlo)
    loss.backward()
    assert cc.grad is not None and torch.isfinite(cc.grad).all()
    assert mlo.grad is not None and torch.isfinite(mlo.grad).all()
    assert all(parameter.grad is None for parameter in scorer.parameters())


def test_scorer_rejects_shape_mismatch():
    scorer = CrossViewScorer(width=8)
    cc = torch.randn(1, 1, 64, 64)
    mlo = torch.randn(1, 1, 32, 64)
    try:
        scorer(cc, mlo)
    except ValueError:
        return
    raise AssertionError("expected shape mismatch to raise ValueError")


def test_generated_preprocessing_preserves_gradient():
    image = torch.rand(2, 3, 40, 60, requires_grad=True)
    prepared = prepare_generated_mammogram(image, size=32)
    assert prepared.shape == (2, 1, 32, 32)
    prepared.square().mean().backward()
    assert image.grad is not None and torch.isfinite(image.grad).all()


def test_generated_preprocessing_with_one_foreground_value():
    image = torch.tensor([[[[1.0]]]], requires_grad=True)
    prepared = prepare_generated_mammogram(image, size=1)
    prepared.sum().backward()
    assert torch.isfinite(prepared).all()
    assert image.grad is not None and torch.isfinite(image.grad).all()

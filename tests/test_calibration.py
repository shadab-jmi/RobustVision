import torch
from torch.utils.data import TensorDataset

from calibration import fit_temperature
from smoke import collect


def test_fit_on_collected_logits():
    logits = torch.eye(10) * 4
    labels = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 0, 0])
    values, targets = collect(torch.nn.Identity(), TensorDataset(logits, labels), "cpu")
    temperature, before, after = fit_temperature(values, targets)
    assert temperature > 0 and after < before
    assert torch.equal((values / temperature).argmax(1), values.argmax(1))

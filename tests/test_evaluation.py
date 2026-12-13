import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from evaluate import accuracy_summary, metrics, raw_outputs


def test_metrics_include_unit_confidence_and_empty_bins():
    logits = torch.tensor([[1000., -1000.], [1000., -1000.]], dtype=torch.float64)
    measured = metrics(logits, torch.tensor([0, 1]))
    assert measured == dict(accuracy=0.5, ece=0.5, nll=1000.,
                            mean_confidence=1., mean_entropy=0.)


def test_cached_logits_keep_sample_and_checkpoint_identity(tmp_path):
    model = torch.nn.Identity()
    labels = np.array([1, 2], dtype=np.uint8)
    indices = np.array([5, 8], dtype=np.int32)
    dataset = TensorDataset(torch.zeros(2, 10), torch.tensor(labels))
    path = tmp_path / "validation.npz"
    first = raw_outputs(path, model, dataset, labels, indices, "a", "cpu")
    assert torch.equal(first, raw_outputs(path, None, dataset, labels, indices, "a", "cpu"))
    with pytest.raises(ValueError, match="identity"):
        raw_outputs(path, None, dataset, labels, indices[::-1], "a", "cpu")
    with pytest.raises(ValueError, match="checkpoint"):
        raw_outputs(path, None, dataset, labels, indices, "b", "cpu")


def test_accuracy_drop_can_be_negative():
    rows = [dict(run_id="run", calibrated=False, corruption=c, severity=s, accuracy=a)
            for c, s, a in [("clean", 0, 0.5), ("fog", 1, 0.75), ("fog", 2, 0.5)]]
    overall = accuracy_summary(rows)[1]
    assert overall["conditions"] == 2 and overall["drop_pp"] == -12.5

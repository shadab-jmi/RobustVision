import torch
from torch.nn.functional import cross_entropy


def fit_temperature(logits, labels):
    logits = logits.detach().double()
    log_temperature = logits.new_zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.5, max_iter=50,
                                  line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = cross_entropy(logits / log_temperature.exp(), labels)
        loss.backward()
        return loss

    baseline = cross_entropy(logits, labels).item()
    optimizer.step(closure)
    temperature = log_temperature.detach().exp()
    fitted = cross_entropy(logits / temperature, labels)
    if (not torch.isfinite(temperature) or temperature <= 0 or
            not torch.isfinite(fitted) or fitted.item() > baseline + 1e-8):
        raise ValueError("Temperature fit did not yield a finite, non-worsening validation NLL")
    return temperature.item(), baseline, fitted.item()

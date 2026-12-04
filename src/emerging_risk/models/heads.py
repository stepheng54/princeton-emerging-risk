"""Count likelihoods for mostly-zero crash counts (CLAUDE.md §7.4.2). Plain MSE is not used.

Every head predicts a log-rate per mile-year; the offset log(exposure) turns it into an expected count.
  * poisson: y ~ Poisson(mu)
  * nb:      y ~ NegBin(mu, theta), one global dispersion theta (learned)
  * zip:     y ~ pi * 0 + (1 - pi) * Poisson(mu), per-segment structural-zero probability pi
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

N_OUTPUTS = {"poisson": 1, "nb": 1, "zip": 2}


def poisson_nll(log_mu: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (torch.exp(log_mu) - y * log_mu + torch.lgamma(y + 1)).mean()


def nb_nll(log_mu: torch.Tensor, log_theta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    theta = torch.exp(log_theta)
    log_denom = torch.logaddexp(log_theta, log_mu)
    ll = (
        torch.lgamma(y + theta) - torch.lgamma(theta) - torch.lgamma(y + 1)
        + theta * (log_theta - log_denom) + y * (log_mu - log_denom)
    )
    return -ll.mean()


def zip_nll(log_mu: torch.Tensor, logit_pi: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    mu = torch.exp(log_mu)
    log_pi = F.logsigmoid(logit_pi)
    log_1m = F.logsigmoid(-logit_pi)
    ll_zero = torch.logaddexp(log_pi, log_1m - mu)
    ll_pos = log_1m + y * log_mu - mu - torch.lgamma(y + 1)
    return -torch.where(y == 0, ll_zero, ll_pos).mean()


def nll(head: str, out: torch.Tensor, offset: torch.Tensor, y: torch.Tensor, log_theta: torch.Tensor | None) -> torch.Tensor:
    log_mu = out[:, 0] + offset
    if head == "poisson":
        return poisson_nll(log_mu, y)
    if head == "nb":
        return nb_nll(log_mu, log_theta, y)
    if head == "zip":
        return zip_nll(log_mu, out[:, 1], y)
    raise ValueError(head)


def expected_rate(head: str, out: torch.Tensor) -> torch.Tensor:
    """Expected crashes per mile-year (the ranking score)."""
    rate = torch.exp(out[:, 0])
    if head == "zip":
        rate = rate * torch.sigmoid(-out[:, 1])
    return rate

"""Detached alternating group/sample weighting, with normalized group expectations."""

import torch


def robust_loss(errors, groups, log_alpha, method, eta, group_sizes):
    losses = []
    ess = []
    for k in range(3):
        e = errors[groups == k]
        assert len(e) > 0
        # 权重计算与误差梯度分离；ERM 在每个工况内使用均匀权重。
        weights = (
            e.detach().softmax(0)
            if method == "2D_GDRO"
            else torch.full_like(e, 1 / len(e))
        )
        losses.append((weights * e).sum())
        ess.append(1 / (len(e) * weights.square().sum()))
    risks = torch.stack(losses)
    if method == "ERM":
        next_log = torch.full_like(
            log_alpha, -torch.log(torch.tensor(3.0, device=log_alpha.device))
        )
    else:
        next_log = (
            log_alpha + eta * (risks.detach() + group_sizes.rsqrt())
        ).log_softmax(0)
    alpha = next_log.exp().detach()
    return (
        (alpha * risks).sum(),
        next_log.detach(),
        torch.stack(ess).detach(),
        risks.detach(),
    )

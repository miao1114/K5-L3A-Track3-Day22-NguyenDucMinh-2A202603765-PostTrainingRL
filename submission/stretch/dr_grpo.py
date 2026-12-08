"""Bonus S4: Dr. GRPO and sequence-level importance sampling (GSPO) variants."""

import math


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Compute Dr. GRPO advantages by subtracting group mean without std division.

    Example (hand calculation):
        rewards = [1.0, 0.0, 0.0, 1.0], G = 4 -> mean = 0.5
        advantages = [0.5, -0.5, -0.5, 0.5]
        (Unlike standard GRPO which divides by sample std + eps = 0.57745 -> +-0.8659)
    """
    if not isinstance(rewards, list) or type(G) is not int or G < 1 or len(rewards) % G != 0:
        raise ValueError("Invalid rewards or G")
    if not rewards:
        return []
    advs: list[float] = []
    for idx in range(0, len(rewards), G):
        group = [float(r) for r in rewards[idx:idx + G]]
        mean_g = sum(group) / G
        advs.extend(r - mean_g for r in group)
    return advs


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]], max_completion_len: int) -> float:
    """Aggregate token losses normalizing by constant (batch_size * max_completion_len).

    Example (hand calculation):
        per_token = [[-1.0], [1.0, 1.0, 1.0]], mask = [[1], [1, 1, 1]], max_completion_len = 4
        sum of masked losses = -1.0 + 3.0 = 2.0
        denominator = 2 * 4 = 8
        Dr. GRPO loss = 2.0 / 8 = 0.25
        (Compare: GRPO = 0.0, DAPO = 2.0 / 4 = 0.5)
    """
    if type(max_completion_len) is not int or max_completion_len < 1:
        raise ValueError("max_completion_len must be a positive int")
    if len(per_token) != len(mask):
        raise ValueError("Shape mismatch")
    if not per_token:
        return 0.0
    total = 0.0
    for losses, m_row in zip(per_token, mask, strict=True):
        if len(losses) != len(m_row):
            raise ValueError("Row shape mismatch")
        for loss_val, m_val in zip(losses, m_row, strict=True):
            if m_val == 1:
                total += float(loss_val)
    return float(total / (len(per_token) * max_completion_len))


def sequence_importance_ratio(token_log_ratios: list[float]) -> float:
    """Compute geometric-mean sequence-level importance ratio exp(mean(log(pi_new / pi_old))).

    Example (hand calculation):
        log ratios = [0.1, 0.3] -> mean = 0.2 -> ratio = exp(0.2) ~= 1.221402758
    """
    if not token_log_ratios:
        raise ValueError("token_log_ratios must be non-empty")
    return math.exp(sum(token_log_ratios) / len(token_log_ratios))


def clipped_sequence_loss(token_log_ratios: list[float], adv: float, eps_low: float = 0.2, eps_high: float = 0.28) -> float:
    """Clipped surrogate loss at sequence level using geometric-mean importance ratio."""
    ratio = sequence_importance_ratio(token_log_ratios)
    clipped = min(max(ratio, 1.0 - eps_low), 1.0 + eps_high)
    return float(-min(ratio * adv, clipped * adv))

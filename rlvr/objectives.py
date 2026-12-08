"""Scalar exercises for grouped policy objectives."""

import math


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean_val = sum(values) / n
    var = sum((x - mean_val) ** 2 for x in values) / (n - 1)
    return math.sqrt(var)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list) or not all(_is_finite_number(r) for r in rewards):
        raise ValueError("rewards must be a list of finite numbers (not bool)")
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive int (not bool)")
    if len(rewards) % G != 0:
        raise ValueError("len(rewards) must be a multiple of G")
    if not _is_finite_number(eps) or eps < 0:
        raise ValueError("eps must be a finite non-negative number (not bool)")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale must be 'group', 'batch', or 'none'")

    if not rewards:
        return [], 0.0

    rewards_f = [float(r) for r in rewards]
    eps_f = float(eps)
    num_groups = len(rewards_f) // G
    batch_std = _sample_std(rewards_f) if scale == "batch" else 0.0

    advantages: list[float] = []
    zero_std_groups = 0
    for idx in range(num_groups):
        group = rewards_f[idx * G:(idx + 1) * G]
        mean_g = sum(group) / G
        std_g = _sample_std(group)
        metric_std = batch_std if scale == "batch" else std_g
        if metric_std <= 1e-8:
            zero_std_groups += 1
        if scale == "group":
            denom = std_g + eps_f
        elif scale == "batch":
            denom = batch_std + eps_f
        else:
            denom = 1.0
        if denom == 0.0:
            advantages.extend([0.0] * G)
        else:
            advantages.extend((r - mean_g) / denom for r in group)

    return advantages, float(zero_std_groups / num_groups)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if not _is_finite_number(ratio) or ratio < 0:
        raise ValueError("ratio must be a finite non-negative number (not bool)")
    if not _is_finite_number(adv):
        raise ValueError("adv must be a finite number (not bool)")
    if not _is_finite_number(eps_low) or eps_low < 0:
        raise ValueError("eps_low must be a finite non-negative number (not bool)")
    if eps_high is None:
        eps_high_val = float(eps_low)
    else:
        if not _is_finite_number(eps_high) or eps_high < 0:
            raise ValueError("eps_high must be a finite non-negative number or None")
        eps_high_val = float(eps_high)

    ratio_f = float(ratio)
    adv_f = float(adv)
    lo = 1.0 - float(eps_low)
    hi = 1.0 + eps_high_val
    clipped = min(max(ratio_f, lo), hi)
    return float(-min(ratio_f * adv_f, clipped * adv_f))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type must be 'grpo' or 'dapo'")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")

    if not per_token:
        return 0.0

    completion_means: list[float] = []
    total_loss = 0.0
    total_tokens = 0

    for losses_row, mask_row in zip(per_token, mask, strict=True):
        if not isinstance(losses_row, list) or not isinstance(mask_row, list) or len(losses_row) != len(mask_row):
            raise ValueError("Each row of per_token and mask must be lists of equal length")
        row_sum = 0.0
        row_count = 0
        for loss_val, m_val in zip(losses_row, mask_row, strict=True):
            if not _is_finite_number(loss_val):
                raise ValueError("All token losses must be finite numbers (not bool)")
            if type(m_val) is not int or m_val not in (0, 1):
                raise ValueError("Mask values must be int 0 or 1 (not bool)")
            if m_val == 1:
                row_sum += float(loss_val)
                row_count += 1
        completion_means.append(row_sum / row_count if row_count > 0 else 0.0)
        total_loss += row_sum
        total_tokens += row_count

    if loss_type == "grpo":
        return float(sum(completion_means) / len(completion_means))
    return float(total_loss / total_tokens) if total_tokens > 0 else 0.0

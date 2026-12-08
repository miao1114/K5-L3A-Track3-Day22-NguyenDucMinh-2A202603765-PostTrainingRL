"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, k must be ints (not bool)")
    if n < 1 or not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Must satisfy 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, and families must be dicts")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters must be a positive int (not bool)")
    if type(seed) is not int:
        raise ValueError("seed must be an int (not bool)")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("a, b, and families must share the same non-empty key set")

    by_family: dict[str, list[float]] = {}
    all_deltas: list[float] = []
    for item_id in sorted(a):
        if not _is_nonempty_str(item_id):
            raise ValueError("All IDs must be non-empty strings")
        val_a = a[item_id]
        val_b = b[item_id]
        fam = families[item_id]
        if not _is_finite_number(val_a) or not _is_finite_number(val_b):
            raise ValueError("Scores in a and b must be finite numbers (not bool)")
        if not _is_nonempty_str(fam):
            raise ValueError("Family names must be non-empty strings")
        delta = float(val_a) - float(val_b)
        by_family.setdefault(fam, []).append(delta)
        all_deltas.append(delta)

    point_est = sum(all_deltas) / len(all_deltas)
    strata = [by_family[fam] for fam in sorted(by_family)]
    total_items = len(all_deltas)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        boot_sum = 0.0
        for deltas in strata:
            m = len(deltas)
            for _ in range(m):
                boot_sum += deltas[rng.randrange(m)]
        boot_means.append(boot_sum / total_items)

    boot_means.sort()
    lo_idx = max(0, min(iters - 1, math.ceil(0.025 * iters) - 1))
    hi_idx = max(0, min(iters - 1, math.ceil(0.975 * iters) - 1))
    return (float(point_est), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def _compute_group_metrics(group_rows: list[dict], k_values: tuple[int, ...]) -> dict:
    by_id_regular: dict[str, list[int]] = {}
    greedy_correct: list[int] = []
    for row in group_rows:
        if row["greedy"]:
            greedy_correct.append(row["correct"])
        else:
            by_id_regular.setdefault(row["id"], []).append(row["correct"])

    metrics: dict = {}
    num_ids = len(by_id_regular)
    for k in k_values:
        metrics[f"pass_at_{k}"] = float(
            sum(pass_at_k(len(corrects), sum(corrects), k) for corrects in by_id_regular.values()) / num_ids
        )
    total_rows = len(group_rows)
    metrics["greedy_accuracy"] = float(sum(greedy_correct) / len(greedy_correct))
    metrics["format_rate"] = float(sum(1 for row in group_rows if row["formatted"]) / total_rows)
    metrics["truncation_rate"] = float(sum(1 for row in group_rows if row["truncated"]) / total_rows)
    metrics["mean_length"] = float(sum(row["length"] for row in group_rows) / total_rows)
    return metrics


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if isinstance(k_list, (str, bytes)) or not hasattr(k_list, "__iter__"):
        raise ValueError("k_list must be a sequence of unique positive ints")
    k_values = tuple(k_list)
    if not k_values or any(type(k) is not int or k < 1 for k in k_values) or len(set(k_values)) != len(k_values):
        raise ValueError("k_list must contain unique positive ints (not bool)")

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = {}
    pair_families: dict[tuple[str, str], str] = {}
    pair_sample_idxs: dict[tuple[str, str], set[int]] = {}
    pair_regular_count: dict[tuple[str, str], int] = {}
    pair_greedy_count: dict[tuple[str, str], int] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        family = row.get("family")
        row_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not _is_nonempty_str(ckpt) or not _is_nonempty_str(family) or not _is_nonempty_str(row_id):
            raise ValueError("checkpoint, family, and id must be non-empty strings")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int (not bool)")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted, and truncated must be bool")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1 (not bool)")
        if type(length) is not int or length < 0:
            raise ValueError("length must be a non-negative int (not bool)")

        pair = (ckpt, row_id)
        if pair in pair_families and pair_families[pair] != family:
            raise ValueError(f"Inconsistent family for {pair}")
        pair_families[pair] = family
        seen_samples = pair_sample_idxs.setdefault(pair, set())
        if sample_idx in seen_samples:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for {pair}")
        seen_samples.add(sample_idx)

        if greedy:
            pair_greedy_count[pair] = pair_greedy_count.get(pair, 0) + 1
        else:
            pair_regular_count[pair] = pair_regular_count.get(pair, 0) + 1

        by_ckpt.setdefault(ckpt, []).append(row)

    max_k = max(k_values)
    for pair in pair_families:
        n_reg = pair_regular_count.get(pair, 0)
        n_greedy = pair_greedy_count.get(pair, 0)
        if n_reg < 1 or n_greedy != 1:
            raise ValueError(f"Pair {pair} must have >= 1 regular sample and exactly 1 greedy sample")
        if max_k > n_reg:
            raise ValueError(f"k={max_k} exceeds regular sample count {n_reg} for {pair}")

    result: dict = {}
    for ckpt in sorted(by_ckpt):
        ckpt_rows = by_ckpt[ckpt]
        ckpt_metrics = _compute_group_metrics(ckpt_rows, k_values)
        by_family_rows: dict[str, list[dict]] = {}
        for row in ckpt_rows:
            by_family_rows.setdefault(row["family"], []).append(row)
        ckpt_metrics["by_family"] = {
            fam: _compute_group_metrics(by_family_rows[fam], k_values)
            for fam in sorted(by_family_rows)
        }
        result[ckpt] = ckpt_metrics
    return result

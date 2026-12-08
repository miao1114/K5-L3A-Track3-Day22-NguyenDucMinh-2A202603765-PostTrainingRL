"""Split tasks and calibrate offline group sampling."""

import json
import math

from .prompting import prompt_hash

_VALID_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_ascii_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


class _ExprParser:
    """Recursive-descent parser for integer arithmetic expressions."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.n = len(text)
        self.pos = 0

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.text[self.pos].isspace():
            self.pos += 1

    def parse(self) -> str:
        result = self._parse_expr()
        self._skip_ws()
        if self.pos != self.n:
            raise ValueError(f"Unexpected trailing character at position {self.pos}")
        return result

    def _parse_expr(self) -> str:
        left = self._parse_term()
        while True:
            self._skip_ws()
            if self.pos < self.n and self.text[self.pos] in ("+", "-"):
                op = self.text[self.pos]
                self.pos += 1
                right = self._parse_term()
                if op == "+":
                    a, b = sorted((left, right))
                    left = f"({a}+{b})"
                else:
                    left = f"({left}-{right})"
            else:
                break
        return left

    def _parse_term(self) -> str:
        left = self._parse_factor()
        while True:
            self._skip_ws()
            if self.pos < self.n and self.text[self.pos] == "*":
                self.pos += 1
                right = self._parse_factor()
                a, b = sorted((left, right))
                left = f"({a}*{b})"
            else:
                break
        return left

    def _parse_factor(self) -> str:
        self._skip_ws()
        if self.pos >= self.n:
            raise ValueError("Unexpected end of expression")
        ch = self.text[self.pos]
        if ch == "(":
            self.pos += 1
            inner = self._parse_expr()
            self._skip_ws()
            if self.pos >= self.n or self.text[self.pos] != ")":
                raise ValueError("Missing closing parenthesis")
            self.pos += 1
            return inner
        if ch == "-":
            if self.pos + 1 >= self.n or not _is_ascii_digit(self.text[self.pos + 1]):
                raise ValueError("Unary minus must immediately precede an ASCII digit")
            start = self.pos
            self.pos += 1
            while self.pos < self.n and _is_ascii_digit(self.text[self.pos]):
                self.pos += 1
            return str(int(self.text[start:self.pos]))
        if _is_ascii_digit(ch):
            start = self.pos
            while self.pos < self.n and _is_ascii_digit(self.text[self.pos]):
                self.pos += 1
            return str(int(self.text[start:self.pos]))
        raise ValueError(f"Unexpected character {ch!r} at position {self.pos}")


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be a str")
    return _ExprParser(expr).parse()


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("heldout_families must be a sequence or set of strings")
    heldout_set = set()
    for fam in heldout_families:
        if not _is_nonempty_str(fam):
            raise ValueError("Each heldout family must be a non-empty str")
        heldout_set.add(fam)

    validated = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("id and family must be non-empty strings")
        if not isinstance(expr, str):
            raise ValueError("expr must be a str")
        fp = expr_fingerprint(expr)
        if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("prompt must be a non-empty list of message dicts")
        p_hash = prompt_hash(prompt)
        if split not in _VALID_SPLITS:
            raise ValueError(f"Invalid split: {split!r}")
        target_split = "heldout" if family in heldout_set else split
        if family not in heldout_set and target_split not in ("train_pool", "dev"):
            raise ValueError("Non-heldout family must have split train_pool or dev")
        canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        validated.append(((row_id, _SPLIT_PRIORITY[target_split], canonical_json), target_split, row_id, p_hash, fp, row))

    validated.sort(key=lambda item: item[0])

    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, target_split, row_id, p_hash, fp, row in validated:
        if row_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        result[target_split].append(dict(row))

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p must be a finite float in [0, 1]")
    if type(G) is not int or G < 1:
        raise ValueError("G must be an int >= 1")
    if G == 1 or p == 0.0 or p == 1.0:
        return 1.0
    p_f = float(p)
    return float((p_f ** G) + ((1.0 - p_f) ** G))


def _validate_passrate_rows(passrates: list[dict]) -> dict[str, dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    by_id: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each passrate row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("id and family must be non-empty strings")
        if row_id in by_id:
            raise ValueError(f"Duplicate id in passrates: {row_id}")
        if type(c) is not int or not (0 <= c <= 8):
            raise ValueError("c must be an int in [0, 8]")
        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise ValueError("n must be int 8 when provided")
        by_id[row_id] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if type(n) is not int or n < 0:
        raise ValueError("n must be a non-negative int")
    if type(lo) is not int or type(hi) is not int or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must be ints with 0 <= lo <= hi <= 8")
    if type(per_family) is not bool:
        raise ValueError("per_family must be a bool")

    _validate_passrate_rows(passrates)
    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))

    if len(eligible) < n:
        raise ValueError(f"Not enough eligible rows ({len(eligible)}) for n={n}")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, list[str]] = {}
    for row in eligible:
        by_family.setdefault(row["family"], []).append(row["id"])

    family_names = sorted(by_family)
    offsets = {fam: 0 for fam in family_names}
    selected: list[str] = []
    while len(selected) < n:
        progressed = False
        for fam in family_names:
            idx = offsets[fam]
            ids_for_fam = by_family[fam]
            if idx < len(ids_for_fam):
                selected.append(ids_for_fam[idx])
                offsets[fam] = idx + 1
                progressed = True
                if len(selected) == n:
                    break
        if not progressed:
            break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if type(G) is not int or G < 1:
        raise ValueError("G must be an int >= 1")
    by_id = _validate_passrate_rows(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids must be a list")
    seen: set[str] = set()
    for row_id in ids:
        if not _is_nonempty_str(row_id):
            raise ValueError("Each id must be a non-empty str")
        if row_id in seen:
            raise ValueError(f"Duplicate id in ids: {row_id}")
        if row_id not in by_id:
            raise ValueError(f"Missing id in passrates: {row_id}")
        seen.add(row_id)
    if not ids:
        return 0.0
    total = sum(zero_std_prob(by_id[row_id]["c"] / 8.0, G) for row_id in ids)
    return float(total / len(ids))

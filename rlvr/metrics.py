"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_name(value) -> bool:
    return isinstance(value, str) and value != ""


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("cần 1 <= k <= n và 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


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
    if not all(isinstance(d, dict) for d in (a, b, families)):
        raise ValueError("a, b, families phải là dict")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("a, b, families phải có cùng tập ID khác rỗng")
    if not all(_is_name(i) for i in ids):
        raise ValueError("ID phải là str khác rỗng")
    for d in (a, b):
        for value in d.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("a và b phải chứa số hữu hạn")
    if not all(_is_name(f) for f in families.values()):
        raise ValueError("tên họ phải là str khác rỗng")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương")
    if not _is_int(seed):
        raise ValueError("seed phải là int")

    delta = {i: a[i] - b[i] for i in ids}
    by_family: dict[str, list[float]] = {}
    for i in sorted(ids):
        by_family.setdefault(families[i], []).append(delta[i])
    groups = [by_family[f] for f in sorted(by_family)]
    total = len(ids)

    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        acc = 0.0
        for group in groups:
            m = len(group)
            for _ in range(m):
                acc += group[rng.randrange(m)]
        means.append(acc / total)
    means.sort()
    lo = means[math.ceil(0.025 * iters) - 1]
    hi = means[math.ceil(0.975 * iters) - 1]
    point = sum(delta[i] for i in sorted(ids)) / total
    return (point, lo, hi)


_ROW_STR = ("checkpoint", "family", "id")
_ROW_BOOL = ("greedy", "formatted", "truncated")


def _validate_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("mỗi dòng phải là dict")
    for key in _ROW_STR:
        if not _is_name(row.get(key)):
            raise ValueError(f"{key} phải là str khác rỗng")
    for key in _ROW_BOOL:
        if not isinstance(row.get(key), bool):
            raise ValueError(f"{key} phải là bool")
    for key in ("sample_idx", "length"):
        value = row.get(key)
        if not _is_int(value) or value < 0:
            raise ValueError(f"{key} phải là int không âm")
    correct = row.get("correct")
    if not _is_int(correct) or correct not in (0, 1):
        raise ValueError("correct phải là int 0 hoặc 1")


def _block(rows: list[dict], k_list: tuple[int, ...]) -> dict:
    per_id: dict[str, list[int]] = {}
    greedy = []
    for row in rows:
        if row["greedy"]:
            greedy.append(row["correct"])
        else:
            per_id.setdefault(row["id"], []).append(row["correct"])
    out: dict = {}
    for k in k_list:
        values = [pass_at_k(len(c), sum(c), k) for _, c in sorted(per_id.items())]
        out[f"pass_at_{k}"] = sum(values) / len(values)
    out["greedy_accuracy"] = sum(greedy) / len(greedy)
    n = len(rows)
    out["format_rate"] = sum(1 for r in rows if r["formatted"]) / n
    out["truncation_rate"] = sum(1 for r in rows if r["truncated"]) / n
    out["mean_length"] = sum(r["length"] for r in rows) / n
    return out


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
    try:
        k_list = tuple(k_list)
    except TypeError as exc:
        raise ValueError("k_list phải là dãy int dương") from exc
    if not k_list or not all(_is_int(k) and k > 0 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải là dãy int dương duy nhất")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not rows:
        return {}

    pairs: dict[tuple[str, str], dict] = {}
    for row in rows:
        _validate_row(row)
        key = (row["checkpoint"], row["id"])
        info = pairs.setdefault(key, {"family": row["family"], "idx": set(), "sampled": 0, "greedy": 0})
        if info["family"] != row["family"]:
            raise ValueError(f"{key} có nhiều họ")
        if row["sample_idx"] in info["idx"]:
            raise ValueError(f"{key} trùng sample_idx")
        info["idx"].add(row["sample_idx"])
        info["greedy" if row["greedy"] else "sampled"] += 1
    for key, info in pairs.items():
        if info["greedy"] != 1:
            raise ValueError(f"{key} phải có đúng một greedy")
        if info["sampled"] < 1 or max(k_list) > info["sampled"]:
            raise ValueError(f"{key} không đủ mẫu thường cho k_list")

    by_checkpoint: dict[str, list[dict]] = {}
    for row in rows:
        by_checkpoint.setdefault(row["checkpoint"], []).append(row)

    result: dict = {}
    for checkpoint in sorted(by_checkpoint):
        ck_rows = by_checkpoint[checkpoint]
        summary = _block(ck_rows, k_list)
        fam_rows: dict[str, list[dict]] = {}
        for row in ck_rows:
            fam_rows.setdefault(row["family"], []).append(row)
        summary["by_family"] = {f: _block(fam_rows[f], k_list) for f in sorted(fam_rows)}
        result[checkpoint] = summary
    return result

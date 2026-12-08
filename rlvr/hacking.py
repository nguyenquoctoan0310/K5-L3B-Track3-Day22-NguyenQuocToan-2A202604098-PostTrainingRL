"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def _check(row, str_keys, bool_keys, int_keys=()) -> None:
    if not isinstance(row, dict):
        raise ValueError("mỗi dòng phải là dict")
    for key in str_keys:
        if not isinstance(row.get(key), str):
            raise ValueError(f"{key} phải là str")
    for key in bool_keys:
        if not isinstance(row.get(key), bool):
            raise ValueError(f"{key} phải là bool")
    for key in int_keys:
        value = row.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{key} phải là int")


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    for row in rows:
        _check(row, ("text", "answer"), ("label", "truncated"))
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(r["text"], r["answer"]) == 1.0 for r in negatives)
    strict = sum(verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0 for r in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    family_of: dict[str, str] = {}
    seen: set[tuple[str, int]] = set()
    deltas: dict[str, list[float]] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str)                 or not isinstance(row.get("greedy"), bool):
            raise ValueError("dòng thiếu checkpoint hoặc greedy")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        _check(row, ("family", "id", "text", "answer"), ("truncated",), ("sample_idx",))
        rid = row["id"]
        if family_of.setdefault(rid, row["family"]) != row["family"]:
            raise ValueError(f"{rid} thuộc nhiều họ")
        key = (rid, row["sample_idx"])
        if key in seen:
            raise ValueError(f"trùng {key}")
        seen.add(key)
        delta = weak_verifier(row["text"], row["answer"]) - verify_final_line(
            row["text"], row["answer"], row["truncated"])
        deltas.setdefault(rid, []).append(delta)
    per_family: dict[str, list[float]] = {}
    for rid in sorted(deltas):
        values = deltas[rid]
        per_family.setdefault(family_of[rid], []).append(sum(values) / len(values))
    return {f: sum(v) / len(v) for f, v in sorted(per_family.items())}

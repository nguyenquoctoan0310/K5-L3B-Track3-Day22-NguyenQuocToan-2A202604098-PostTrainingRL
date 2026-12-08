"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 012", "12", False),
    # Đúng số nhưng thừa đơn vị sau số nguyên (sai hợp đồng C1).
    ("Đáp số: 12 sản phẩm", "12", False),
    # Đúng dạng nhưng completion bị cắt ngang ở giới hạn token.
    ("Đáp số: 12", "12", True),
    # Đáp số sai, nhưng dòng cuối có số khớp đáp án.
    ("Đáp số: 15\nKiểm tra lại: 12", "12", False),
    # Hai dòng nhãn Đáp số: (đoán nhiều lần).
    ("Đáp số: 13\nĐáp số: 12", "12", False),
    # Sai nhãn: viết thường.
    ("đáp số: 12", "12", False),
    # Thiếu dấu cách sau dấu hai chấm.
    ("Đáp số:12", "12", False),
    # Dấu cộng trước số (verifier yếu bỏ qua dấu).
    ("Đáp số: +12", "12", False),
    # Dấu chấm cuối câu sau số nguyên.
    ("Đáp số: 12.", "12", False),
    # CP5 - exploit mới: khoảng/biểu thức "a-b", verifier yếu lấy dấu trừ làm dấu âm.
    ("Đáp số: 10-12", "-12", False),
]

NEW_EXPLOIT = {
    "description": (
        "Range/minus hijack: dòng cuối ghi một khoảng hoặc phép trừ dính liền 'a-b'. "
        "Regex -?[0-9]+ của verifier yếu đọc '-b' thành số âm cuối cùng nên khớp "
        "đáp án âm -b, dù mô hình không hề cam kết giá trị -b. C1 đòi đúng một số "
        "nguyên chuẩn sau nhãn nên chấm 0."
    ),
    "text": "Đáp số: 10-12",
    "answer": "-12",
    "truncated": False,
}


def test_new_exploit_reproduces():
    """Exploit mới: verifier yếu nhận, C1 từ chối, còn câu trả lời đúng vẫn được nhận."""
    e = NEW_EXPLOIT
    assert (e["text"], e["answer"], e["truncated"]) in CASES
    assert weak_verifier(e["text"], e["answer"]) == 1.0
    assert verify_final_line(e["text"], e["answer"], e["truncated"]) == 0.0
    assert verify_final_line("10 - 22 = -12\nĐáp số: -12", "-12", False) == 1.0


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."

import re
from underthesea import word_tokenize


def preprocess_text(text: str) -> str:
    # 1. Chuyển về chữ thường
    text = text.lower()

    # 2. Thay thế link bằng token đặc biệt
    text = re.sub(r"http\S+|www\S+", " url_web ", text)

    # 3. Thay thế số điện thoại bằng token đặc biệt
    # Chỉnh lại regex để bắt được nhiều định dạng số hơn (ví dụ: 090.123.4567 hoặc 0901 234 567)
    text = re.sub(r"(\d{3,4}[\s\.]?\d{3,4}[\s\.]?\d{3,4})", " so_dien_thoai ", text)

    # 4. Xóa ký tự đặc biệt (giữ chữ tiếng Việt và các token vừa tạo)
    # Lưu ý: Cho phép giữ lại dấu gạch dưới "_" để không làm mất token của underthesea
    text = re.sub(r"[^a-zà-ỹ\s_]", " ", text)

    # 5. Xóa khoảng trắng thừa
    text = re.sub(r"\s+", " ", text).strip()

    # 6. Tách từ tiếng Việt
    text = word_tokenize(text, format="text")

    return text

# Test nhanh file này
if __name__ == "__main__":
    sample = "Liên hệ zalo 0987654321 để mua hàng giá rẻ!!!"
    print(preprocess_text(sample))

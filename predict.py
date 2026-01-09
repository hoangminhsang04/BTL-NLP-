import joblib
from preprocess import preprocess_text

# =========================
# Load model
# =========================
MODEL_PATH = "model/svm_model.pkl"

data = joblib.load(MODEL_PATH)
model = data["model"]
vectorizer = data["vectorizer"]

print("=== PHÁT HIỆN BÌNH LUẬN QUẢNG CÁO ===")
print("Gõ 'exit' để thoát\n")

while True:
    comment = input("Nhập bình luận: ")

    if comment.lower() == "exit":
        print("Thoát chương trình.")
        break

    clean_text = preprocess_text(comment)
    X = vectorizer.transform([clean_text])
    pred = model.predict(X)[0]

    if pred == 1:
        print("➡️  Kết quả: QUẢNG CÁO 🚫\n")
    else:
        print("➡️  Kết quả: KHÔNG QUẢNG CÁO ✅\n")

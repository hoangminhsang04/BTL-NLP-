import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score

from preprocess import preprocess_text


# =========================
# 1. Đọc dữ liệu
# =========================
DATA_PATH = "data/comments.csv"

df = pd.read_csv(DATA_PATH)

texts = df["text"].astype(str)
labels = df["label"]


# =========================
# 2. Tiền xử lý văn bản
# =========================
print("🔄 Đang tiền xử lý dữ liệu...")

texts_clean = texts.apply(preprocess_text)
df["clean_text"] = texts_clean
df.to_csv("data/comments_clean.csv", index=False)


# =========================
# 3. Vector hóa TF-IDF
# =========================
print("🔄 Đang vector hóa TF-IDF...")

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 3)
)

X = vectorizer.fit_transform(texts_clean)
y = labels


# =========================
# 4. Chia tập train / test
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =========================
# 5. Huấn luyện mô hình SVM
# =========================
print("🚀 Đang huấn luyện mô hình SVM...")

# Thêm class_weight để xử lý mất cân bằng dữ liệu
model = LinearSVC(class_weight='balanced', random_state=42)
model.fit(X_train, y_train)


# =========================
# 6. Đánh giá mô hình
# =========================
print("\n📊 KẾT QUẢ ĐÁNH GIÁ")

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# =========================
# 7. Lưu mô hình
# =========================
MODEL_PATH = "model/svm_model.pkl"

joblib.dump(
    {
        "model": model,
        "vectorizer": vectorizer
    },
    MODEL_PATH
)

print(f"\n💾 Đã lưu mô hình tại: {MODEL_PATH}")

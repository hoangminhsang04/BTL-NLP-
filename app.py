from flask import Flask, request, render_template_string
import joblib

from preprocess import preprocess_text

# =========================
# 1. Load model
# =========================
MODEL_PATH = "model/svm_model.pkl"

data = joblib.load(MODEL_PATH)
model = data["model"]
vectorizer = data["vectorizer"]

# =========================
# 2. Flask app
# =========================
app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>AI Detector - Apple Style</title>
    <style>
        :root {
            --bg-color: #F5F5F7;
            --card-bg: rgba(255, 255, 255, 0.8);
            --accent-color: #0071e3;
            --text-color: #1d1d1f;
            --secondary-text: #86868b;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-color);
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
            margin: 0;
            -webkit-font-smoothing: antialiased;
        }

        .container {
            width: 100%;
            max-width: 500px;
            padding: 40px;
            background: var(--card-bg);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border-radius: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.05);
            text-align: center;
            margin: 20px;
        }

        h2 {
            font-size: 24px;
            font-weight: 600;
            margin-bottom: 10px;
            letter-spacing: -0.5px;
        }

        p.subtitle {
            color: var(--secondary-text);
            font-size: 14px;
            margin-bottom: 30px;
        }

        textarea {
            width: 100%;
            padding: 15px;
            border-radius: 15px;
            border: 1px solid #d2d2d7;
            background: rgba(255, 255, 255, 0.5);
            font-size: 16px;
            resize: none;
            box-sizing: border-box;
            transition: all 0.3s ease;
            outline: none;
        }

        textarea:focus {
            border-color: var(--accent-color);
            box-shadow: 0 0 0 4px rgba(0, 113, 227, 0.1);
        }

        button {
            margin-top: 20px;
            background-color: var(--accent-color);
            color: white;
            border: none;
            padding: 12px 30px;
            border-radius: 20px;
            font-size: 16px;
            font-weight: 500;
            cursor: pointer;
            transition: transform 0.2s ease, background-color 0.2s ease;
        }

        button:hover {
            background-color: #0077ed;
            transform: scale(1.02);
        }

        button:active {
            transform: scale(0.98);
        }

        .result-box {
            margin-top: 30px;
            padding: 20px;
            border-radius: 15px;
            animation: fadeIn 0.5s ease;
        }

        .spam {
            background: #fff2f2;
            color: #ff3b30;
            border: 1px solid #ffbaba;
        }

        .ham {
            background: #f2fff5;
            color: #34c759;
            border: 1px solid #baf7c8;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
    </style>
</head>
<body>
    <div class="container">
        <h2>Phát hiện Quảng cáo</h2>
        <p class="subtitle">Sử dụng Trí tuệ nhân tạo để phân loại bình luận</p>

        <form method="post">
            <textarea name="comment" rows="5" 
            placeholder="Nhập nội dung cần kiểm tra...">{{ comment }}</textarea>
            <button type="submit">Phân tích ngay</button>
        </form>

        {% if result is not none %}
            <div class="result-box {{ 'spam' if '🚫' in result else 'ham' }}">
                <span style="font-size: 14px; display: block; margin-bottom: 5px; opacity: 0.8;">KẾT QUẢ PHÂN TÍCH</span>
                <strong style="font-size: 18px;">{{ result }}</strong>
            </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    comment = ""

    if request.method == "POST":
        comment = request.form["comment"]

        clean_text = preprocess_text(comment)
        X = vectorizer.transform([clean_text])
        pred = model.predict(X)[0]

        result = "QUẢNG CÁO 🚫" if pred == 1 else "KHÔNG QUẢNG CÁO ✅"

    return render_template_string(HTML, result=result, comment=comment)


# =========================
# 3. Run app
# =========================
if __name__ == "__main__":
    app.run(debug=True)

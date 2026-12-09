import gc
import math
import os
import re
import zipfile

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

st.set_page_config(
    page_title="Phân loại Tin tức Thật & Giả",
    page_icon="📰",
    layout="wide",
)

SAMPLE_REAL = {
    "title": "U.S. Senate passes bipartisan infrastructure funding bill after months of talks",
    "content": (
        "WASHINGTON (Reuters) - The U.S. Senate on Tuesday voted to approve a major "
        "bipartisan infrastructure package aimed at modernizing roads, bridges, and "
        "public transit systems across the country, sending the legislation to the "
        "House of Representatives for final consideration."
    ),
}

SAMPLE_FAKE = {
    "title": "SHOCKING: Secret government weather machine discovered controlling storms!",
    "content": (
        "Anonymous insiders claim that a hidden underground facility has been using "
        "giant antennas to manipulate hurricanes and erase citizens' memories. "
        "Mainstream media refuses to report this unbelievable truth!"
    ),
}


def clean_text(text: str) -> str:
    """Tiền xử lý văn bản đồng nhất với notebook thực nghiệm."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_dataset_file(zip_name: str, csv_name: str) -> pd.DataFrame:
    """Tự động tìm và đọc dữ liệu từ file .zip hoặc .csv ở thư mục gốc hoặc thư mục data/."""
    base_dir = os.path.dirname(os.path.abspath(__file__))

    zip_candidates = [
        os.path.join(base_dir, zip_name),
        os.path.join(base_dir, "data", zip_name),
        zip_name,
        os.path.join("data", zip_name),
    ]
    for path in zip_candidates:
        if os.path.exists(path):
            with zipfile.ZipFile(path, "r") as zf:
                csv_files = [
                    name for name in zf.namelist()
                    if name.lower().endswith(".csv") and not name.startswith("__MACOSX")
                ]
                if not csv_files:
                    raise FileNotFoundError(f"Không tìm thấy file .csv bên trong {path}")
                with zf.open(csv_files[0]) as f:
                    return pd.read_csv(f, usecols=lambda c: c in {"title", "text"})

    csv_candidates = [
        os.path.join(base_dir, csv_name),
        os.path.join(base_dir, "data", csv_name),
        csv_name,
        os.path.join("data", csv_name),
    ]
    for path in csv_candidates:
        if os.path.exists(path):
            return pd.read_csv(path, usecols=lambda c: c in {"title", "text"})

    raise FileNotFoundError(
        f"Không tìm thấy {zip_name} hoặc {csv_name} trên repository GitHub."
    )


@st.cache_resource(show_spinner="Đang tải dữ liệu từ Fake.zip & True.zip và huấn luyện 3 mô hình...")
def load_and_train_models():
    """Đọc dữ liệu, trích xuất TF-IDF và huấn luyện 3 thuật toán (cache 1 lần duy nhất)."""
    fake = load_dataset_file("Fake.zip", "Fake.csv")
    true = load_dataset_file("True.zip", "True.csv")

    fake["label"] = 0  # 0: Tin giả
    true["label"] = 1  # 1: Tin thật

    data = pd.concat([fake, true], ignore_index=True)
    del fake, true

    if "title" not in data.columns:
        data["title"] = ""
    if "text" not in data.columns:
        data["text"] = ""

    data["title"] = data["title"].fillna("")
    data["text"] = data["text"].fillna("")
    data["content"] = data["title"] + " " + data["text"]
    data = data[data["content"].str.strip() != ""]
    data = data.drop_duplicates(subset=["content"])
    data["content"] = data["content"].apply(clean_text)

    stats = {
        "total": int(len(data)),
        "fake": int((data["label"] == 0).sum()),
        "true": int((data["label"] == 1).sum()),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        data["content"],
        data["label"],
        test_size=0.2,
        random_state=42,
        stratify=data["label"],
    )
    del data
    gc.collect()

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_df=0.95,
        min_df=2,
        ngram_range=(1, 2),
        max_features=100000,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    del X_train, X_test
    gc.collect()

    classifiers = {
        "SVM (LinearSVC)": LinearSVC(random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Naive Bayes (MultinomialNB)": MultinomialNB(),
    }

    trained_models = {}
    eval_rows = []

    for name, clf in classifiers.items():
        clf.fit(X_train_tfidf, y_train)
        y_pred = clf.predict(X_test_tfidf)
        trained_models[name] = clf
        eval_rows.append(
            {
                "Thuật toán": name,
                "Accuracy (%)": round(accuracy_score(y_test, y_pred) * 100, 2),
                "Precision (%)": round(precision_score(y_test, y_pred) * 100, 2),
                "Recall (%)": round(recall_score(y_test, y_pred) * 100, 2),
                "F1-score (%)": round(f1_score(y_test, y_pred) * 100, 2),
            }
        )

    del X_train_tfidf, X_test_tfidf, y_train, y_test
    gc.collect()

    metrics_df = pd.DataFrame(eval_rows).sort_values(
        by="F1-score (%)", ascending=False
    ).reset_index(drop=True)

    return vectorizer, trained_models, metrics_df, stats


def predict_article(model, vec_text):
    """Dự đoán nhãn (0: Tin giả, 1: Tin thật) và độ tin cậy ước tính (%)."""
    pred = int(model.predict(vec_text)[0])

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec_text)[0]
        confidence = float(proba[pred]) * 100.0
    else:
        score = float(model.decision_function(vec_text)[0])
        prob_real = 1.0 / (1.0 + math.exp(-max(min(score, 50.0), -50.0)))
        confidence = (prob_real if pred == 1 else (1.0 - prob_real)) * 100.0

    return pred, round(confidence, 2)


# --- Khởi tạo trạng thái ô nhập liệu ---
if "title_input" not in st.session_state:
    st.session_state.title_input = ""
if "content_input" not in st.session_state:
    st.session_state.content_input = ""


def set_sample(sample: dict):
    st.session_state.title_input = sample["title"]
    st.session_state.content_input = sample["content"]


def clear_inputs():
    st.session_state.title_input = ""
    st.session_state.content_input = ""


# --- Giao diện chính ---
st.title("📰 Phân loại Tin tức Thật và Giả (Fake News Detection)")
st.caption(
    "Ứng dụng Web Streamlit sử dụng TF-IDF (1–2 gram) và 3 thuật toán Học máy có giám sát "
    "trên bộ dữ liệu bản tin tiếng Anh (Fake.zip & True.zip)."
)

try:
    vectorizer, trained_models, metrics_df, stats = load_and_train_models()
except Exception as e:
    st.error(f"Không thể khởi tạo mô hình: {e}")
    st.stop()

with st.sidebar:
    st.header("📊 Thông tin thực nghiệm")
    st.metric("Tổng số bài viết sau tiền xử lý", f"{stats['total']:,}")
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("Tin giả (0)", f"{stats['fake']:,}")
    col_s2.metric("Tin thật (1)", f"{stats['true']:,}")

    st.divider()
    st.subheader("Hiệu năng trên tập kiểm tra (20%)")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    st.divider()
    st.info(
        "Lưu ý: Mô hình được huấn luyện trên tập dữ liệu báo chí **tiếng Anh**, "
        "vui lòng nhập tiêu đề hoặc nội dung bài báo bằng tiếng Anh để đạt độ chính xác cao nhất."
    )

tab_predict, tab_benchmark = st.tabs(["🔍 Kiểm tra bài báo", "📈 So sánh mô hình"])

with tab_predict:
    btn_col1, btn_col2, btn_col3, _ = st.columns([1.2, 1.2, 1, 2.6])
    btn_col1.button("Nạp mẫu Tin thật", on_click=set_sample, args=(SAMPLE_REAL,), use_container_width=True)
    btn_col2.button("Nạp mẫu Tin giả", on_click=set_sample, args=(SAMPLE_FAKE,), use_container_width=True)
    btn_col3.button("Xóa nội dung", on_click=clear_inputs, use_container_width=True)

    selected_model = st.selectbox(
        "Chọn thuật toán phân loại chính:",
        options=list(trained_models.keys()),
        index=0,
    )

    title = st.text_input(
        "Tiêu đề bài báo (Title - tiếng Anh):",
        key="title_input",
        placeholder="Nhập tiêu đề bài báo tiếng Anh...",
    )
    content = st.text_area(
        "Nội dung bài báo (Text - tiếng Anh):",
        key="content_input",
        height=180,
        placeholder="Dán nội dung bài báo tiếng Anh vào đây...",
    )

    if st.button("Phân loại bài báo", type="primary", use_container_width=True):
        raw_text = f"{title} {content}".strip()
        cleaned = clean_text(raw_text)

        if not cleaned:
            st.warning("Vui lòng nhập tiêu đề hoặc nội dung bài báo tiếng Anh trước khi kiểm tra.")
        else:
            vec_text = vectorizer.transform([cleaned])
            comparison_rows = []
            primary_result = None

            for name, clf in trained_models.items():
                pred, conf = predict_article(clf, vec_text)
                status = "Tin thật (Real)" if pred == 1 else "Tin giả (Fake)"
                row = {
                    "Mô hình": name,
                    "Kết quả phân loại": status,
                    "Nhãn": pred,
                    "Độ tin cậy (%)": conf,
                }
                comparison_rows.append(row)
                if name == selected_model:
                    primary_result = row

            if primary_result["Nhãn"] == 1:
                st.success(
                    f"**Kết quả ({primary_result['Mô hình']}): {primary_result['Kết quả phân loại']}** "
                    f"— Nhãn: `1` | Độ tin cậy ước tính: **{primary_result['Độ tin cậy (%)']}%**"
                )
            else:
                st.error(
                    f"**Kết quả ({primary_result['Mô hình']}): {primary_result['Kết quả phân loại']}** "
                    f"— Nhãn: `0` | Độ tin cậy ước tính: **{primary_result['Độ tin cậy (%)']}%**"
                )

            st.subheader("Đối chiếu kết quả của cả 3 mô hình")
            st.dataframe(
                pd.DataFrame(comparison_rows),
                use_container_width=True,
                hide_index=True,
            )

with tab_benchmark:
    st.subheader("Bảng tổng hợp 4 chỉ số đánh giá (Accuracy, Precision, Recall, F1-score)")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    st.subheader("Biểu đồ so sánh hiệu năng (%)")
    chart_df = metrics_df.set_index("Thuật toán")[
        ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1-score (%)"]
    ]
    st.bar_chart(chart_df)

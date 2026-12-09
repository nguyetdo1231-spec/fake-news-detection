# Phân loại Tin tức Thật và Giả (Fake News Classification)

Dự án thực nghiệm bài toán phân loại tin tức tiếng Anh thành **Tin giả (`0`)** và **Tin thật (`1`)** bằng kỹ thuật trích xuất đặc trưng **TF-IDF** kết hợp với ba thuật toán Học máy có giám sát: **Naive Bayes (`MultinomialNB`)**, **Logistic Regression**, và **SVM (`LinearSVC`)**.

---

## 1. Cấu trúc thư mục

```text
fake-news-classification/
├── data/
│   ├── Fake.zip                        # Bộ dữ liệu tin giả (23.481 bài, nén .zip < 25 MB)
│   └── True.zip                        # Bộ dữ liệu tin thật (21.417 bài, nén .zip < 25 MB)
├── notebooks/
│   └── fake_news_experiment.ipynb      # Notebook thực nghiệm, huấn luyện, trực quan hóa & xuất mô hình
├── results/
│   └── ket_qua_thuc_nghiem.csv         # Bảng tổng hợp kết quả đánh giá 3 mô hình
├── .gitignore                          # Danh sách tệp bỏ qua khi đẩy lên Git
├── requirements.txt                    # Danh sách thư viện Python cần thiết
└── README.md                           # Tài liệu mô tả dự án
```

> **Lưu ý về dữ liệu:** Hai tệp `Fake.csv` (~62,8 MB) và `True.csv` (~53,6 MB) được nén thành `Fake.zip` (~22,6 MB) và `True.zip` (~17,8 MB) để đảm bảo dưới ngưỡng giới hạn **25 MB/tệp** khi tải lên giao diện web GitHub. Notebook đã được cấu hình để `pandas.read_csv()` đọc trực tiếp từ file `.zip` mà không cần giải nén thủ công.

---

## 2. Mô tả dữ liệu và quy trình xử lý

### Thống kê bộ dữ liệu

| Giai đoạn | Tin giả (`0`) | Tin thật (`1`) | Tổng số bài viết |
| :--- | :---: | :---: | :---: |
| Dữ liệu thô ban đầu (`Fake.csv`, `True.csv`) | 23.481 | 21.417 | 44.898 |
| Đã loại bỏ (bài rỗng & trùng lặp nội dung) | 5.573 | 220 | 5.793 |
| **Dữ liệu sau tiền xử lý** | **17.908 (45,8%)** | **21.197 (54,2%)** | **39.105 (100%)** |

Mỗi tệp gốc gồm 4 cột (`title`, `text`, `subject`, `date`) và không có giá trị thiếu (`0` missing values).

### Quy trình thực nghiệm

1. **Gán nhãn và gộp dữ liệu:** Gán nhãn `0` cho tin giả, `1` cho tin thật và gộp hai tập thành bảng 44.898 dòng.
2. **Tiền xử lý văn bản:**
   - Ghép `title` và `text` thành cột `content`.
   - Loại bỏ các bài viết rỗng và các bài viết trùng lặp theo cột `content`.
   - Chuẩn hóa chữ thường, loại bỏ đường dẫn URL (`http...`, `www...`), thẻ HTML và khoảng trắng thừa.
3. **Chia tập dữ liệu:** Chia theo tỷ lệ **80/20** có phân tầng (`stratify=y`, `random_state=42`):
   - **Tập huấn luyện (Train):** 31.284 bài viết
   - **Tập kiểm tra (Test):** 7.821 bài viết (3.582 Tin giả và 4.239 Tin thật)
4. **Trích xuất đặc trưng TF-IDF:**
   - `TfidfVectorizer(stop_words="english", max_df=0.95, min_df=2, ngram_range=(1, 2), max_features=100000)`
5. **Huấn luyện mô hình (trong `sklearn.pipeline.Pipeline`):**
   - **Naive Bayes:** `MultinomialNB()`
   - **Logistic Regression:** `LogisticRegression(max_iter=1000, random_state=42)`
   - **SVM:** `LinearSVC(random_state=42)`

---

## 3. Kết quả thực nghiệm

Đánh giá trên tập kiểm tra gồm **7.821 bài viết** (chi tiết lưu tại `results/ket_qua_thuc_nghiem.csv`):

| Thuật toán | Accuracy | Precision | Recall | F1-score |
| :--- | :---: | :---: | :---: | :---: |
| **Naive Bayes (`MultinomialNB`)** | 0.9532 | 0.9540 | 0.9599 | 0.9570 |
| **Logistic Regression** | 0.9868 | 0.9827 | 0.9932 | 0.9879 |
| **SVM (`LinearSVC`)** | **0.9940** | **0.9913** | **0.9976** | **0.9945** |

- **SVM (`LinearSVC`)** đạt hiệu năng cao nhất trên cả 4 chỉ số, với F1-score đạt **0.9945** (Accuracy **99,40%**).
- **Logistic Regression** đạt F1-score **0.9879** (Accuracy **98,68%**) và được dùng ở ô cuối cùng của notebook để xuất ra tệp mô hình `fake_news_model.pkl` qua `joblib`.
- **Naive Bayes** đạt F1-score **0.9570** (Accuracy **95,32%**), có tốc độ huấn luyện nhanh nhất.

---

## 4. Hướng dẫn cài đặt và chạy thực nghiệm

### Cách 1: Chạy trên máy tính cá nhân (Jupyter Notebook)

1. Clone repository về máy:
   ```bash
   git clone https://github.com/<ten-tai-khoan-cua-ban>/<ten-repo>.git
   cd <ten-repo>
   ```
2. Tạo môi trường ảo (khuyến nghị) và cài đặt thư viện:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS / Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
3. Khởi chạy Jupyter Notebook và mở `notebooks/fake_news_experiment.ipynb`:
   ```bash
   jupyter notebook notebooks/fake_news_experiment.ipynb
   ```

### Cách 2: Chạy trên Google Colab

1. Mở tệp `notebooks/fake_news_experiment.ipynb` trên Google Colab.
2. Tải `Fake.zip` và `True.zip` (hoặc `Fake.csv` và `True.csv`) vào thư mục làm việc của Colab khi ô đầu tiên yêu cầu.
3. Chọn **Runtime → Run all** để chạy toàn bộ quy trình.

---

## 5. Hướng dẫn đẩy thư mục này lên GitHub

Sau khi giải nén gói dự án trên máy tính, bạn có thể đẩy lên GitHub bằng một trong hai cách:

### Dùng dòng lệnh Git (khuyên dùng)

Mở Terminal / Git Bash ngay bên trong thư mục `fake-news-classification/` và chạy:

```bash
git init
git add .
git commit -m "Initial commit: Fake News Classification experiment and dataset"
git branch -M main
git remote add origin https://github.com/<ten-tai-khoan-cua-ban>/<ten-repo>.git
git push -u origin main
```

### Tải trực tiếp qua giao diện Web GitHub

1. Tạo một repository mới trên [GitHub](https://github.com/new).
2. Chọn **uploading an existing file** (hoặc **Add file → Upload files**).
3. Kéo thả toàn bộ các thư mục (`data`, `notebooks`, `results`) và các tệp (`README.md`, `requirements.txt`, `.gitignore`) bên trong `fake-news-classification/` vào trình duyệt, sau đó nhấn **Commit changes**.

---

## 6. Ghi chú hướng phát triển

- Tập tin thật (`True.csv`) chứa các chuỗi nhận diện nguồn tin ở đầu bài (ví dụ `WASHINGTON (Reuters) -`). Trong các phiên bản cải tiến tiếp theo, có thể loại bỏ tiền tố nguồn tin này trước khi trích xuất TF-IDF để đánh giá sát hơn khả năng tổng quát hóa trên nguồn tin mới.
- Có thể đảo thứ tự gọi hàm `clean_text()` trước `drop_duplicates()` để loại bỏ triệt để các bài viết trùng nội dung nhưng khác định dạng chữ hoa/thường hoặc đường link.

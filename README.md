# Phân tích cảm xúc phản hồi tiếng Việt với PhoBERT

Hệ thống phân loại phản hồi tiếng Việt thành ba lớp **Tiêu cực**, **Trung tính** và **Tích cực** trên bộ dữ liệu UIT-VSFC. Dự án so sánh mười mô hình.

1. TF-IDF + Logistic Regression
2. TF-IDF + Linear SVM
3. CNN
4. BiLSTM
5. PhoBERT-base-v2
6. TF-IDF + Complement Naive Bayes
7. TF-IDF + KNN
8. TF-IDF/SVD + Random Forest
9. TF-IDF/SVD + Histogram Gradient Boosting
10. TF-IDF/SVD + MLP

Kết quả được đánh giá bằng Accuracy, Macro Precision, Macro Recall, Macro F1 và Weighted F1. Giao diện dự đoán được xây dựng bằng Streamlit.

EduPulse VN có ba khu vực gồm tổng quan phản hồi, kiểm thử trực tiếp với nhiều mô hình trên cùng một câu và so sánh năm độ đo trên tập test.

Huấn luyện lại năm mô hình bổ sung và chạy kiểm thử tích hợp từ thư mục dự án:

```powershell
.\.venv\Scripts\python.exe train_additional.py
.\.venv\Scripts\python.exe -m tests.check_dashboard
```

Lệnh huấn luyện lại cập nhật các artifact tương ứng. Lệnh kiểm thử dùng các artifact đã lưu.

## Cấu trúc dự án

```text
TTNT/
├── app.py
├── train_baseline.py
├── train_linear_svm.py
├── train_additional.py
├── train_neural.py
├── train_phobert.py
├── requirements.txt
├── data/UIT-VSFC/
│   ├── train/{sents.txt,sentiments.txt,topics.txt}
│   ├── dev/{sents.txt,sentiments.txt,topics.txt}
│   └── test/{sents.txt,sentiments.txt,topics.txt}
├── src/
│   ├── config.py
│   ├── data.py
│   ├── metrics.py
│   └── text.py
└── artifacts/                 # Được tạo sau khi huấn luyện
```

## Cài đặt

Môi trường đã kiểm thử dùng Python 3.13. Chạy lệnh sau từ thư mục dự án trong PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Nếu máy có GPU NVIDIA, hãy cài bản PyTorch tương ứng với CUDA theo hướng dẫn chính thức của PyTorch trước khi cài các thư viện còn lại.

## Chuẩn bị dữ liệu và mô hình

Lấy dữ liệu từ nguồn UIT-VSFC ở cuối README. Đặt ba thư mục `train`, `dev`, `test` trong `data/UIT-VSFC`. Mỗi thư mục cần `sents.txt`, `sentiments.txt` và `topics.txt`. Trên máy đã có dữ liệu và mô hình, có thể đặt hai biến môi trường trỏ đến thư mục hiện có:

```powershell
$env:EDUPULSE_DATA_DIR = (Resolve-Path 'data/UIT-VSFC').Path
$env:EDUPULSE_ARTIFACTS_DIR = (Resolve-Path 'artifacts').Path
```

Thư mục mô hình cần chứa các thư mục con theo tên trong `src/catalog.py`. Có thể sao chép thư mục mô hình từ lần huấn luyện trước hoặc chạy toàn bộ các lệnh huấn luyện bên dưới. Chỉ nạp tệp trọng số và pipeline từ nguồn tin cậy.

## Huấn luyện và đánh giá

Huấn luyện baseline trước để có kết quả nhanh:

```powershell
.\.venv\Scripts\python.exe train_baseline.py
```

Huấn luyện Linear SVM:

```powershell
.\.venv\Scripts\python.exe train_linear_svm.py
```

Huấn luyện Complement Naive Bayes, KNN, Random Forest, Histogram Gradient Boosting và MLP:

```powershell
.\.venv\Scripts\python.exe train_additional.py
```

Huấn luyện CNN và BiLSTM. Hai mô hình tự dùng class weight, chọn checkpoint có
Macro F1 tốt nhất trên tập dev và dừng sớm nếu kết quả không cải thiện:

```powershell
.\.venv\Scripts\python.exe train_neural.py --model cnn --epochs 10
.\.venv\Scripts\python.exe train_neural.py --model bilstm --epochs 10
```

Máy chỉ có CPU có thể giảm kích thước batch hoặc số chiều ẩn:

```powershell
.\.venv\Scripts\python.exe train_neural.py --model bilstm --batch-size 32 --hidden-dim 96
```

Fine-tune PhoBERT:

```powershell
.\.venv\Scripts\python.exe train_phobert.py --epochs 5 --batch-size 16
```

Máy không có GPU NVIDIA có thể dùng notebook Colab đã chuẩn bị sẵn:

1. Mở `notebooks/train_phobert_colab.ipynb` bằng Google Colab.
2. Chọn **Runtime → Change runtime type → T4 GPU**.
3. Chọn **Runtime → Run all** và tải `phobert-uit-vsfc.zip` ở ô cuối.
4. Chép tệp ZIP vào thư mục dự án rồi cài mô hình:

```powershell
.\install_phobert.ps1 -ZipPath .\phobert-uit-vsfc.zip
```

Nếu GPU ít VRAM, dùng batch nhỏ và tích lũy gradient:

```powershell
.\.venv\Scripts\python.exe train_phobert.py --batch-size 4 --gradient-accumulation-steps 4
```

Mỗi chương trình lưu mô hình, kết quả 5 độ đo và dự đoán trên tập test trong `artifacts/`. PhoBERT tự chọn checkpoint có Macro F1 tốt nhất trên tập dev.

## Chạy website

Khởi chạy ứng dụng:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Mở địa chỉ Local URL mà Streamlit hiển thị. Giao diện báo trạng thái khi dữ liệu hoặc mô hình chưa sẵn sàng. Kiểm thử đầy đủ cần dữ liệu và kết quả đã lưu cho cả 10 mô hình.

## Dataset và ánh xạ nhãn

- Dataset: [UIT-VSFC](https://github.com/kietnv/uit-vsfc)
- Nguồn tệp dữ liệu: [Google Drive](https://drive.google.com/drive/folders/1HooABJyrddVGzll7fgkJ6VzkG_XuWfRu)
- `0`: Tiêu cực
- `1`: Trung tính
- `2`: Tích cực

UIT-VSFC có 11.426 mẫu train, 1.583 mẫu dev và 3.166 mẫu test.


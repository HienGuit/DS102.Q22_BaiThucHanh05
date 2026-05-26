# DS102 Lab05: K-means và Gaussian Mixture Model

Bài lab cài đặt K-means và Gaussian Mixture Model (GMM) bằng NumPy, áp dụng EM cho dữ liệu Gaussian tổng hợp và tách nền ảnh `cow.jpg`.

## Cấu trúc

```text
.
├── data/                 # Ảnh đầu vào
├── clustering_models/    # Package thuật toán và xử lý ảnh
├── notebooks/            # Đề bài lý thuyết và notebook lời giải
├── tests/                # Kiểm thử tự động
├── outputs/              # Kết quả sinh khi chạy notebook (không commit)
└── pyproject.toml
```

Các module chính:

- `clustering_models.datasets`: sinh dữ liệu A1, A2 và A3.
- `clustering_models.kmeans`: K-means thuần NumPy với nhiều lần khởi tạo.
- `clustering_models.gmm`: GMM covariance đầy đủ, huấn luyện bằng EM.
- `clustering_models.segmentation`: lọc nền ảnh bằng GMM trên đặc trưng RGB.
- `clustering_models.visualization`: hàm vẽ phục vụ notebook.

## Cài đặt và chạy

```bash
python -m pip install -r requirements.txt
```

Hoặc cài package ở chế độ editable cùng các dependency tùy chọn:

```bash
python -m pip install -e ".[notebook,test]"
```

Sau đó chạy kiểm thử và notebook:

```bash
python -m pytest -q
jupyter nbconvert --to notebook --execute --inplace notebooks/assignments.ipynb
```

Notebook đã lưu sẵn các kết quả minh họa. Khi chạy lại, ảnh tách nền được sinh trong `outputs/`.

## Ghi chú bài tập

Ở Assignment K-means 2, đề có mâu thuẫn về tổng số mẫu. Lời giải sử dụng ba kích thước cụm `1200/200/1000`, tương ứng với ba tâm trong đề, tổng cộng `2400` điểm.

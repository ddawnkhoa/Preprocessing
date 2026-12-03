# Tiền xử lý dữ liệu

Đồ án gồm hai phần: chuỗi thời gian tiêu thụ điện và phân loại cảm xúc văn bản IMDB. Đây là cấu trúc khởi tạo; các phân tích, kết quả và thông tin cá nhân sẽ được bổ sung trong quá trình thực hiện.

- Sinh viên: **Lý Đăng Khoa**
- MSSV: **24127060**
- Jupyter Book đã xuất bản: **chưa xuất bản**
- Dữ liệu điện: [Electricity Hourly](https://huggingface.co/datasets/LeoTungAnh/electricity_hourly) (theo giờ, 2012–2014; sẽ kiểm tra và tổng hợp theo ngày).
- Dữ liệu văn bản: [IMDB](https://huggingface.co/datasets/stanfordnlp/imdb) (đánh giá phim, hai nhãn cảm xúc).

## Cài đặt và build

Yêu cầu Python 3.10 hoặc 3.11. Từ thư mục gốc, trong PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter-book build book
```

Mở `book/_build/html/index.html` để xem book. Các thư viện phân tích và hướng dẫn tải dữ liệu sẽ được bổ sung cùng với các notebook tương ứng. Dữ liệu thô và kết quả xử lý được lưu cục bộ dưới `data/`, không commit vào Git.

## Cấu trúc

- `book/`: cấu hình, các notebook phân tích và chương tổng kết.
- `src/`: mã Python dùng chung khi cần.
- `data/raw/`, `data/processed/`: dữ liệu cục bộ; chỉ theo dõi tệp giữ thư mục.

Nguồn dữ liệu và tài nguyên ngoài được dẫn liên kết ở trên. Không có kết quả phân tích nào được khẳng định ở giai đoạn khởi tạo.

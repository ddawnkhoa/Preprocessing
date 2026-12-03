# Tiền xử lý dữ liệu

Đồ án gồm hai phần: chuỗi thời gian tiêu thụ điện và phân loại cảm xúc văn bản IMDB. Đây là cấu trúc khởi tạo; các phân tích, kết quả và thông tin cá nhân sẽ được bổ sung trong quá trình thực hiện.

- Sinh viên: **Lý Đăng Khoa**
- MSSV: **24127060**
- Jupyter Book đã xuất bản: **chưa xuất bản**
- Dữ liệu điện: [Electricity Hourly của Monash trên Hugging Face](https://huggingface.co/datasets/sktime/tsf-datasets/tree/main/electricity_hourly_dataset). Bản theo giờ gồm 321 chuỗi khách hàng tại Bồ Đào Nha, giai đoạn 2012–2014. [Hồ sơ bộ dữ liệu Monash](https://zenodo.org/records/3898439), [nguồn gốc UCI](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014).
- Dữ liệu văn bản: [IMDB](https://huggingface.co/datasets/stanfordnlp/imdb) (đánh giá phim, hai nhãn cảm xúc).

## Cài đặt và build

Yêu cầu Python 3.11. Từ thư mục `24127060`, trong PowerShell (đảm bảo lệnh `python` trỏ đến Python 3.11):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter-book build book
```

Mở `book/_build/html/index.html` để xem book. `requirements.txt` liệt kê các thư viện trực tiếp cho cả hai phần. Sentence Transformer và PyTorch cần thêm dung lượng tải về.

## Chuẩn bị dữ liệu

Chạy từ đầu notebook `01_time_series_eda.ipynb` và `03_text_eda.ipynb`, hoặc chạy lệnh build ở trên. Hai notebook tải các phiên bản cố định từ Hugging Face ở lần chạy đầu. Các lần sau dùng lại tệp trong `data/raw/huggingface/`.

- `data/processed/electricity_daily.parquet` chứa một hàng mỗi ngày, ba cột khách hàng và chỉ mục `date`. Mỗi giá trị là công suất trung bình ngày (kW).
- `data/processed/imdb_train.parquet` và `data/processed/imdb_test.parquet` chứa `text` và `label` (0 là tiêu cực, 1 là tích cực). Tập train loại các văn bản trùng nguyên văn với test, các bản sao nội bộ và các nhóm có nhãn mâu thuẫn. Tập test giữ nguyên.

Dữ liệu thô và bảng đã chuẩn bị được lưu cục bộ, bỏ qua trong Git.

## Cấu trúc

- `book/`: cấu hình, các notebook phân tích và chương tổng kết.
- `src/`: mã Python dùng chung khi cần.
- `data/raw/`, `data/processed/`: dữ liệu cục bộ; chỉ theo dõi tệp giữ thư mục.

Nguồn dữ liệu và tài nguyên ngoài được dẫn liên kết ở trên. Không có kết quả phân tích nào được khẳng định ở giai đoạn khởi tạo.

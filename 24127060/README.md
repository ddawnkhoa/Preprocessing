# Tiền xử lý dữ liệu

Đồ án phân tích thống kê, tiền xử lý và đánh giá dữ liệu chuỗi thời gian tiêu thụ điện cùng văn bản đánh giá phim IMDB. Các notebook là nguồn của một Jupyter Book; chương tổng kết đọc lại kết quả do các notebook xuất ra.

- Sinh viên: **Lý Đăng Khoa**
- MSSV: **24127060**
- Jupyter Book đã xuất bản: **https://ddawnkhoa.github.io/Preprocessing/**
- Dữ liệu điện: [Electricity Hourly của Monash trên Hugging Face](https://huggingface.co/datasets/sktime/tsf-datasets/tree/main/electricity_hourly_dataset). Bản theo giờ gồm 321 chuỗi khách hàng tại Bồ Đào Nha, giai đoạn 2012–2014. [Hồ sơ bộ dữ liệu Monash](https://zenodo.org/records/3898439), [nguồn gốc UCI](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014).
- Dữ liệu văn bản: [IMDB](https://huggingface.co/datasets/stanfordnlp/imdb) (đánh giá phim, hai nhãn cảm xúc).

## Cài đặt và build

Yêu cầu Python 3.11. Từ thư mục `24127060`, trong PowerShell (đảm bảo lệnh `python` trỏ đến Python 3.11):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock.txt
jupyter-book build book
```

Mở `book/_build/html/index.html` để xem book. `requirements.txt` liệt kê dependency trực tiếp; `requirements.lock.txt` cố định các dependency trực tiếp và gián tiếp của môi trường Windows x86-64, Python 3.11 đã kiểm tra. Sentence Transformer và PyTorch cần thêm dung lượng tải về; chạy cả book trên CPU có thể mất nhiều phút.

## Chuẩn bị dữ liệu

Chạy các notebook theo thứ tự mục lục, hoặc chạy lệnh build ở trên. Các notebook tải dữ liệu và mô hình từ Hugging Face theo revision cố định, cùng tài nguyên NLTK ở lần chạy đầu. Các lần sau dùng lại dữ liệu trong `data/raw/`. Chương báo cáo đọc các bảng kết quả do ba notebook phân tích xuất vào `data/processed/`; cần chạy các chương trước khi chạy riêng notebook báo cáo.

- `data/processed/electricity_daily.parquet` chứa một hàng mỗi ngày, ba cột khách hàng và chỉ mục `date`. Mỗi giá trị là công suất trung bình ngày (kW).
- `data/processed/imdb_train.parquet` và `data/processed/imdb_test.parquet` chứa `text` và `label` (0 là tiêu cực, 1 là tích cực). Tập train loại các văn bản trùng nguyên văn với test, các bản sao nội bộ và các nhóm có nhãn mâu thuẫn. Tập test giữ nguyên.
- Các tệp `*_report.json` chứa bảng kết quả trung gian để tái tạo chương tổng kết.

Dữ liệu thô và bảng đã chuẩn bị được lưu cục bộ, bỏ qua trong Git.

## Cấu trúc

- `book/`: cấu hình, các notebook phân tích và chương tổng kết.
- `src/`: mã Python dùng chung khi cần.
- `data/raw/`, `data/processed/`: dữ liệu cục bộ; chỉ theo dõi tệp giữ thư mục.

## Chạy kiểm tra

```powershell
python -m unittest discover -s tests -v
```

Kiểm tra bao gồm thống kê Phillips–Perron với các giá trị tham chiếu, xử lý đầu vào không hợp lệ, vị trí word cloud và khả năng huấn luyện Skip-gram. Tập test IMDB và test chuỗi thời gian đã được sử dụng cho các phân tích trong book; không xem chúng là dữ liệu độc lập cho những quyết định được đưa ra sau khi đã xem kết quả.

## Tài nguyên

- [Sentence Transformer all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), mô hình pretrained trong phần nâng cao.
- [Hướng dẫn Jupyter Book](https://jupyterbook.org/en/stable/intro.html).
- [PyTorch: Word embeddings](https://pytorch.org/tutorials/beginner/nlp/word_embeddings_tutorial.html).
- [statsmodels: MacKinnon p-value](https://www.statsmodels.org/stable/generated/statsmodels.tsa.adfvalues.mackinnonp.html).

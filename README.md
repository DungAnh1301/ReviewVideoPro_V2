# ReviewVideo Pro V2

Công cụ dựng và đăng video tự động trên Windows: tải video nguồn, phân tích bằng AI, dựng theo phong cách CapCut, tạo phụ đề, xuất bản nhiều Part và tự động đăng lên YouTube/TikTok.

## Yêu cầu

- Windows 10/11
- Python 3.11+ (khuyến nghị 3.13)
- FFmpeg, Chrome/Playwright và các thành phần cần thiết khác theo tính năng đang dùng
- Cài thư viện:

```powershell
pip install -r requirements.txt
```

## Chạy tool

```powershell
python app_v2.py
```

Hoặc chạy file `CHAY_V2_DEBUG.bat`.

## Cấu hình

Repo **không chứa** `config.json`, cookie, database hay dữ liệu người dùng. Khi chạy lần đầu, tool tự tạo cấu hình mặc định; có thể chỉnh trong giao diện hoặc tạo `config.json` tại thư mục gốc.

Các khóa API không được đưa lên Git. Có thể cấu hình:

- **Gemini / AGY**: chọn trong tab **Hệ Thống → AI / Model**
- **API Sheet (XingchiAPI, AgentRouter, API tùy chỉnh)**: xem hướng dẫn trong `HOWTO_API_SHEET.md`
- **Cloud sync cookie**: đặt qua giao diện hoặc `config.json`

Sao chép `version.example.json` thành `version.json` rồi điền URL/secret cloud sync của riêng bạn nếu muốn dùng đồng bộ cookie và tự cập nhật từ GitHub Release.

## Kiểm thử

```powershell
$env:PYTHONIOENCODING = 'utf-8'
python -m unittest discover -s tests
python app_v2.py --self-test
```

## Cấu trúc chính

| Đường dẫn | Mô tả |
|---|---|
| `app_v2.py` | Giao diện chính và điều phối tính năng |
| `review_engine/` | Pipeline phân tích AI, dựng kịch bản, xuất video, CapCut export |
| `core/` | Xử lý video/audio, upload YouTube, GPM, cấu hình, API pool, VPN, cloud sync |
| `studios/` | Các studio chỉnh sửa hiển thị trên GUI |
| `assets/`, `luts/`, `forms/` | Tài nguyên giao diện, font và form mẫu |
| `vendor/` | Thư viện CapCut TTS đi kèm |
| `tests/` | Bộ test offline |
| `google_apps_script_sync.gs` | Mã Apps Script mẫu cho đồng bộ cookie và API Sheet |
| `HOWTO_API_SHEET.md` | Hướng dẫn cấu hình API Sheet |

## Lưu ý bảo mật

- Không commit `config.json`, `version.json`, thư mục `data/`, cookie, API key hoặc database.
- Nếu vô tình làm lộ API key, hãy thu hồi và tạo key mới ngay.
- File `google_apps_script_sync.gs` chỉ là mã mẫu; khi triển khai thật phải đặt `SYNC_SECRET`, `API_POOL_SECRET` và URL Web App riêng.

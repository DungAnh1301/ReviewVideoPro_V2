# ReviewVideo Pro V2

Công cụ dựng và đăng video tự động trên Windows: tải video nguồn, phân tích bằng AI, dựng theo phong cách CapCut, tạo phụ đề, xuất bản nhiều Part và tự động đăng lên YouTube/TikTok.

## Cài đặt nhanh (máy mới)

1. Vào tab **Releases** của repo: https://github.com/DungAnh1301/ReviewVideoPro_V2/releases
2. Tải file **`ReviewVideoPro_V2_Full_v2.0.0.zip`** (bản đầy đủ: Python runtime, PySide6, FFmpeg, FFprobe, Deno, tất cả thư viện cần thiết).
3. Giải nén ra một thư mục (ví dụ `D:\ReviewVideoPro_V2`).
4. Chạy **`ReviewVideoPro_V2.exe`** trong thư mục đó.

Bản đầy đủ không cần cài Python, không cần cài thư viện thủ công. Máy vẫn cần Chrome/Playwright cho luồng đăng YouTube/TikTok, GPM Login/ExpressVPN nếu dùng đăng tự động.

> File cài đặt **không chứa** `config.json`, cookie, database hay API key. Lần đầu chạy, tool tự tạo cấu hình mặc định; nhập API key / Cookie / API Sheet trong tab **Hệ Thống**.

## Tự động cập nhật

- Khi khởi động, app tự kiểm tra bản phát hành mới nhất trên GitHub Release (im lặng).
- Nếu có bản mới: app tự tải gói cập nhật, kiểm tra SHA-256, rồi tự thay code và khởi động lại.
- Nếu đang có job chạy, app chờ job hiện tại xong rồi mới cập nhật để không làm gián đoạn render/đăng video.
- Có thể kiểm tra thủ công trong **Hệ Thống → 5. Cập nhật phần mềm → Kiểm tra cập nhật**.
- Cập nhật chỉ thay code (`app_v2.py`, `core/`, `review_engine/`, `studios/`, `assets/`, ...); luôn giữ nguyên `config.json`, `data/`, `runtime/`, `bin/`, `vendor/`, `system_data/`, `output/`, `temp/`.

## Chạy từ source (cho lập trình viên)

Yêu cầu: Windows 10/11, Python 3.11+ (khuyến nghị 3.13), FFmpeg/FFprobe, Deno và Chrome/Playwright cho tính năng đăng video.

```powershell
pip install -r requirements.txt
python app_v2.py
```

Hoặc chạy `CHAY_V2_DEBUG.bat`.

### Các thư viện chính

`PySide6`, `faster-whisper`, `yt-dlp`, `curl_cffi`, `opencv-python`, `scenedetect`, `edge-tts`, `gTTS`, `requests`, `certifi`, `selenium`, `pillow`, `youtube-transcript-api`, `websocket-client`, `PyYAML`, `pycryptodomex`, `numpy`.

Các key AI (Gemini/AGY, XingchiAPI, AgentRouter, API tùy chỉnh) và API Sheet được cấu hình trong app hoặc file `config.json` cục bộ — xem `HOWTO_API_SHEET.md`.

### Cloud sync & `version.json`

- `version.json` chứa phiên bản và repo dùng cho tự động cập nhật: `{"version": "2.0.0", "github_repo": "DungAnh1301/ReviewVideoPro_V2"}`.
- Không đưa secret cloud sync vào `version.json`/repo. Nếu cần đồng bộ cookie giữa các máy, cấu hình URL/secret trong app (hoặc `config.json`) như trước.
- Gói release được tạo bởi script sẽ tự sinh `version.json` tương ứng từng phiên bản.

## Kiểm thử

```powershell
$env:PYTHONIOENCODING = 'utf-8'
python -m unittest discover -s tests
python app_v2.py --self-test
```

## Phát hành phiên bản mới (maintainer)

Mỗi lần phát hành mới chỉ cần tăng số hiệu phiên bản:

```powershell
# 1. Tạo gói update code + latest.json (không chứa secret/data)
python build_release.py --version 2.0.1 --notes "Sửa lỗi ..."

# 2. Phát hành lên GitHub Release (tự tạo tag v2.0.1 + đính kèm zip code + latest.json)
python build_release.py --version 2.0.1 --notes "Sửa lỗi ..." --publish

# 3. (Khi có phiên bản đầu tiên cần bản cài đặt đầy đủ) tạo gói offline full:
python build_offline_installer.py --version 2.0.1
# rồi upload file release_out\ReviewVideoPro_V2_Full_v2.0.1.zip lên Release v2.0.1
```

Yêu cầu: đã cài `gh` CLI và đăng nhập tài khoản có quyền ghi repo `DungAnh1301/ReviewVideoPro_V2`.

### Cấu trúc script đóng gói

| File | Chức năng |
|---|---|
| `build_release.py` | Tạo `release_out/ReviewVideoPro_V2_v<ver>.zip` (code update) + `release_out/latest.json`; `--publish` đăng GitHub Release |
| `build_offline_installer.py` | Tạo `release_out/ReviewVideoPro_V2_Full_v<ver>.zip` gồm code + Python embeddable + toàn bộ thư viện + FFmpeg/FFprobe + Deno + launcher |
| `launcher_v2_exe.py` | Launcher Windows `ReviewVideoPro_V2.exe` tìm `runtime/python` và mở `app_v2.py` |
| `core/update_manager.py` | Kiểm tra/tải update, xác minh SHA-256, mở updater |
| `core/updater.py` | Tiến trình thay file, backup/rollback, rồi mở lại app |
| `version.example.json` | Mẫu `version.json` (repo + version; không secret) |

## Cấu trúc chính

| Đường dẫn | Mô tả |
|---|---|
| `app_v2.py` | Giao diện chính và điều phối tính năng |
| `core/` | Xử lý video/audio, upload YouTube, GPM, cấu hình, API pool, VPN, cloud sync, auto-update |
| `review_engine/` | Pipeline phân tích AI, dựng kịch bản, xuất video, CapCut export |
| `studios/` | Các studio chỉnh sửa hiển thị trên GUI |
| `assets/`, `luts/`, `forms/` | Tài nguyên giao diện, font và form mẫu |
| `vendor/` | Thư viện CapCut TTS đi kèm |
| `core/bkt_db.py` | Mã quản lý SQLite và nâng cấp cấu trúc bảng khi mở V2. Trình cập nhật cũ giữ nguyên cả thư mục `data/`. |
| `data/` | Chỉ commit `__init__.py` và `bkt_db.py` để tương thích với script cũ. DB, cookie và thiết lập cá nhân được `.gitignore`. |
| `tests/` | Bộ test offline |

## Lưu ý bảo mật

- Không commit `config.json`, `version.json` thật, thư mục `data/`, cookie, API key, database, log, backup hay `release_out/`.
- File `google_apps_script_sync.gs` chỉ là mã mẫu; khi triển khai thật phải đặt `SYNC_SECRET`, `API_POOL_SECRET` và URL Web App riêng.
- Nếu vô tình làm lộ API key, hãy thu hồi và tạo key mới ngay.

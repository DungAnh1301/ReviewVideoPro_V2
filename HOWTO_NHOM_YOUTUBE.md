# Thêm link YouTube vào kênh đang có

Mỗi dòng trong **Kho YouTube** đã là một nhóm. Nick TikTok và Motip đang gán cho dòng đó được giữ nguyên.

## Cách dùng

1. Bấm đúp vào kênh trong **Kho YouTube**, hoặc chọn kênh rồi bấm **Sửa / Thêm link**.
2. Dán link kênh hoặc `@handle` vào ô **Thêm link YouTube vào kênh này**, mỗi dòng một link.
3. Bấm lưu ngay trong cửa sổ đó.

Tool tự gom các link vào cùng dòng, dùng chung nick TikTok và Motip. Cột **Số kênh** cho biết dòng đó có bao nhiêu nguồn. Các nguồn trong cùng dòng có cơ hội nhận lượt ngang nhau.

Muốn bỏ một link đã thêm, mở lại cửa sổ đó, xóa dòng link rồi lưu. Link được bỏ sẽ trở về kênh riêng với Motip trước khi tham gia.

## Canh và đăng tiếp

- Kênh đang bật **Canh V2** thì link mới thêm sẽ theo trạng thái Canh đó. Tool tự đăng ký link mới khi VPS đang kết nối. Nếu VPS đang ngắt, việc đăng ký được thử khi kết nối lại. Lỗi đăng ký được ghi rõ trong log.
- Nút **Canh V2** trên một dòng điều khiển các nguồn trong dòng đó.
- **Canh chỉ nhận video vừa phát hành.** Video phải ra sau khi bật Canh, kết nối VPS và gắn nick đang hoạt động. Tool bỏ qua tin lịch sử, tin thiếu giờ phát hành hợp lệ và tin đến muộn hơn 60 giây. Muốn chạy video cũ, hãy dán link video vào hàng đợi.
- Nếu chưa có nick hoạt động, tool bỏ qua video và chỉ ghi nhớ mã để tránh nhận trùng. Khi mở lại tool, bật lại Canh hay đổi nick, các bài Canh cũ chưa chạy sẽ không tự render. Nếu bài đã đăng dở, chọn **Đăng Tiếp Bài Này** để tiếp tục bằng MP4 đã lưu.
- Mốc 60 giây chỉ áp dụng khi nhận tin. Video mới đã nhận trong phiên Canh hiện tại vẫn được chờ bài đang chạy hoàn tất.
- Khi bấm Dừng hoặc nick đã đăng trong ngày, bài Canh bị dừng hoặc bị chặn sẽ không tự chạy lại. **Đăng Tiếp Bài Này** chỉ dùng các Part MP4 đã có. Nếu thiếu tệp, tool sẽ báo lỗi và không tự render lại bài Canh.
- Video mới từ Canh được ưu tiên trước bài pending dán tay. Những bài pending dán tay cùng kênh/nhóm và cùng nick tự chuyển sang **Bỏ qua**, kèm lý do nhường lượt. Nếu trùng chính video đang chờ, tool dùng lại công việc đó và nâng ưu tiên để tránh render hai lần. Bài đang chạy và công việc đã đăng một Part được giữ nguyên.
- Khi Auto-Up, mỗi nick nhận một video nguồn mỗi ngày UTC và được đăng đủ các Part. Đã đăng một Part thì tiếp tục công việc đó bằng **Đăng Tiếp Bài Này** nếu bị ngắt.
- **Chỉ MP4** vẫn cho render mà không dùng lượt đăng của nhóm.
- Thông báo web và Telegram giữ theo từng nguồn YouTube.

Ô thêm link nhận `youtube.com/@handle`, `youtube.com/channel/UC...` hoặc `@handle`. Dán link kênh vào ô này. Link video để ở hàng đợi chạy video như trước.

Nếu dán một kênh riêng đã có trong kho, tool gom kênh đó vào dòng đang sửa và giữ các nick đã gán trong cùng nhóm. Nếu link đã thuộc một nhóm nhiều nguồn khác, tool báo rõ để tránh gộp nhầm hai nhóm đang chạy.

Sau khi lượt đang chạy kết thúc, đóng tool và mở lại bằng `CHAY_V2_DEBUG.bat` để nạp giao diện mới. Việc kiểm thử dùng dữ liệu tạm, không đăng TikTok thật hoặc dừng phiên tool đang chạy.

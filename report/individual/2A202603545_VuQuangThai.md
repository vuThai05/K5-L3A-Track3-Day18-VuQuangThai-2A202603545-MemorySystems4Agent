# Báo cáo cá nhân — Vũ Quang Thái

- Họ và tên: Vũ Quang Thái
- MSSV: 2A202603545
- Link repo: https://github.com/vuThai05/K5-L3A-Track3-Day18-VuQuangThai-2A202603545-MemorySystems4Agent. 
- Commit nộp bài: 1658b4391797e54fa0e3773258fd5a2a122bc951

Bản này minh họa phần bắt buộc và kết quả chạy trong môi trường hiện tại. Số liệu thay đổi khi sửa thiết kế hoặc cấu hình; không thay thế kết quả tự chạy của người học.

## Thiết kế

- Baseline giữ lịch sử theo cặp người dùng và thread trong RAM; thread mới không có lịch sử cũ.
- Advanced ghi fact theo trường trong User.md riêng cho từng người dùng; fact mới cập nhật cùng trường. Câu hỏi và một số câu nhiễu được bỏ qua.
- Compact giữ các message gần nhất, tóm tắt phần cũ khi vượt ngưỡng, cập nhật fact đã có trong summary khi nhận đính chính và đếm số lần nén. Profile, summary và recent đều được tính vào prompt.
- Estimator lấy số ký tự sau khi bỏ khoảng trắng hai đầu, chia 4 và làm tròn lên; chuỗi rỗng bằng 0. Đây là ước lượng, không phải tokenizer hay hóa đơn API.

## Benchmark

Kết quả từ [benchmark.txt](../../lab/results/benchmark.txt):

| Bộ | Agent | Token hội thoại | Token prompt | Recall | Quality | Tăng bộ nhớ (byte) | Compactions |
|---|---|---:|---:|---:|---:|---:|---:|
| Standard | Baseline | 2057 | 9864 | 0.00 | 0.00 | 0 | 0 |
| Standard | Advanced | 2834 | 18004 | 0.89 | 4.46 | 361 | 0 |
| Stress | Baseline | 2451 | 20959 | 0.00 | 0.00 | 0 | 0 |
| Stress | Advanced | 2785 | 9080 | 0.83 | 4.17 | 251 | 11 |

Mỗi câu recall dùng một thread mới ngay sau conversation. Mỗi suite bắt đầu bằng state tạm; hai agent nhận cùng thứ tự dữ liệu. Token hội thoại cộng input và output một lần; token prompt cộng context được xử lý ở từng lượt, kể cả recall. Recall so khớp sau chuẩn hóa NFC và casefold: đủ các chuỗi được 1, một phần được 0,5, không có hoặc danh sách rỗng được 0. Quality bằng 5 × recall, trong khoảng 0–5; phép đo không đánh giá ngữ nghĩa của mô hình thật.

Ở Standard, Advanced xử lý nhiều prompt hơn do mang theo hồ sơ và chưa compact. Ở Stress, compact giảm prompt từ 20959 xuống 9080 token ước lượng, nhưng không bảo đảm giữ mọi chi tiết cũ. Profile tăng kích thước; bản tóm tắt có thể bỏ sót thông tin; trích xuất bằng biểu thức và so khớp chuỗi có thể nhầm ý hoặc bỏ lỡ cách diễn đạt mới.

## Kiểm chứng

Log ở [pytest-core.txt](../../lab/results/pytest-core.txt) và [pytest-student.txt](../../lab/results/pytest-student.txt). Test cá nhân kiểm tra CRUD, compact nhiều lần, đính chính trong summary, nhớ qua phiên, tải prompt, câu hỏi không có dấu hỏi và tách người dùng khi trùng thread. 

## Bonus

- B1 — Ngưỡng tin cậy: câu có dấu hiệu phỏng đoán nhận mức 0,5; câu khẳng định nhận 0,9. Config mặc định 0,7. Test đối chứng cho thấy ngưỡng 0,7 bỏ qua một fact phỏng đoán, còn 0,4 cho phép ghi; đây là heuristic, không phải xác suất đã hiệu chỉnh.
- B2 — Memory decay: đặt MEMORY_DECAY_ENABLED=1 để bật. Fact bị xóa khỏi profile sau 20 lượt của cùng user không nhắc đúng giá trị; nhắc lại hoặc cập nhật đặt bộ đếm về 0. Bộ đếm được lưu qua lần tạo lại agent. Mặc định tắt. Có nguy cơ quên fact vẫn đúng; do dựa trên so khớp văn bản, cách diễn đạt khác có thể không được tính là nhắc lại. Summary và lịch sử đã giữ vẫn có thể chứa thông tin cũ.
- B3 — Live: dùng cấu hình provider OpenAI và model gpt-6-luna trong .env, gọi Responses API bằng thư viện chuẩn. Hai lượt dữ liệu giả lập được đối chứng với offline trong [live-comparison.txt](../../lab/results/live-comparison.txt); log này được tạo trước lần cải thiện trích xuất và compact gần nhất, chưa chạy live lại trên phiên bản hiện tại. Lệnh tái hiện: python lab/tests/student/live_compare.py; cần key hợp lệ và quyền truy cập mạng. Live có chi phí theo mức sử dụng; log chỉ chứa token hội thoại ước lượng, không phải số token hay hóa đơn provider báo. Không ghi key vào repo.

Điểm bonus cần được đối chiếu theo rubric; các test không tự xác định điểm chấm.

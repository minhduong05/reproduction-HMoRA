# Kiểm tra ZIP và OpenBookQA — 10/11/2026

Ba ZIP là các phần của cùng lượt tải Drive, có 145 đường dẫn file duy nhất, không trùng đường dẫn. Chỉ đọc metadata, kết quả, dự đoán và tokenizer; không giải nén weights/optimizer. Không chạy GPU.

| Run | Đúng / tổng | Test | Paper | Chênh lệch điểm % |
|---|---:|---:|---:|---:|
| HMoRA gốc | 315/500 | 63,00% | 83,23% | −20,23 |
| Lightweight | 324/500 | 64,80% | 82,20% | −17,40 |

Đã kiểm tra:

- Hai run dùng đúng cùng 500 câu và nhãn, chỉ số 0–499 của split test.
- Đối chiếu dữ liệu chính thức `allenai/openbookqa`, config main, revision `388097ea7776314e93a529163e0fea805b8a6454`: không có sai khác câu hỏi, thứ tự lựa chọn, nhãn hay định dạng sau formatter.
- Tokenizer lấy từ checkpoint best đã xuất. A/B/C/D là token đơn, IDs 32/33/34/35.
- Đầu vào đã bọc prompt dài nhất 136 token, không có câu vượt giới hạn 1024. Không thấy nguyên nhân truncation trong OpenBookQA.
- Toàn bộ prediction khớp argmax của scores được lưu; accuracy khớp result.json.
- Kiểm tra 24 hoán vị nhãn toàn cục: hoán vị đồng nhất đạt cao nhất ở cả hai run. Không thấy bằng chứng lỗi đảo cột A/B/C/D toàn cục.
- Hash mã nguồn lưu trong environment.json của hai run khớp code hiện tại sau chuẩn hóa newline.
- Cả hai cùng đúng 298 câu, cùng sai 159 câu; bản gốc đúng riêng 17, lightweight đúng riêng 26.
- Có 14 câu hòa điểm cao nhất ở bản gốc (10 câu sai), 5 ở lightweight (4 câu sai). Chỉ sửa lựa chọn ở các câu hòa không đủ bù khoảng cách paper; chưa kiểm tra ảnh hưởng BF16 nói chung.

Kết luận: xác nhận khoảng cách test là thật trong kết quả đã xuất. Đã loại trừ được thiếu mẫu, sai nhãn so dữ liệu chính thức, truncation và lệch argmax/accuracy ở dữ liệu lưu. Chưa xác định được nguyên nhân khoảng cách với paper; không được suy ra chắc chắn do seed, dữ liệu train, cách fine-tune hay lỗi của paper. Kiểm tra này chưa chạy lại forward để xác minh logits và chưa kiểm chứng toàn bộ triển khai phương pháp.

Chi tiết số liệu và giới hạn kiểm tra nằm trong `OPENBOOKQA_AUDIT_20261110.json`. Cần giữ đủ ba ZIP làm bản sao lưu; từng ZIP không phải bản đầy đủ của run.

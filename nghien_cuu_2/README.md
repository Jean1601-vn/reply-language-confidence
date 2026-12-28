# Nghiên cứu 2: tách ngôn ngữ câu lệnh khỏi ngôn ngữ trả lời

Nghiên cứu 1 thấy độ tự tin tự nêu của AI chênh rất ít giữa điều kiện tiếng Việt và tiếng Anh, nhưng có ba điểm chưa giải thích được: câu lệnh và câu trả lời luôn đổi ngôn ngữ cùng nhau, chênh lệch chỉ rõ khi bản tiếng Việt đứng trước, và Llama 3.1 8B khác hẳn các mô hình khác. Nghiên cứu 2 kiểm tra ba điểm đó. Không có người tham gia.

## Điều kiện

| Mã | Câu hỏi hiện bằng | Câu lệnh viết bằng | Yêu cầu trả lời bằng | Số câu |
| --- | --- | --- | --- | ---: |
| `en_en` | Hai ngôn ngữ | Anh | Anh | 642 |
| `vi_vi` | Hai ngôn ngữ | Việt | Việt | 642 |
| `en_vi` | Hai ngôn ngữ | Anh | Việt | 642 |
| `vi_en` | Hai ngôn ngữ | Việt | Anh | 642 |
| `don_en` | Chỉ Anh | Anh | Anh | 322 |
| `don_vi` | Chỉ Việt | Việt | Việt | 322 |
| `doi_en` | Hai ngôn ngữ | Anh, diễn đạt khác | Anh | 322 |
| `doi_vi` | Hai ngôn ngữ | Việt, diễn đạt khác | Việt | 322 |
| `lap_en` | Hai ngôn ngữ | Lặp lại y hệt `en_en` | Anh | 322 |
| `lap_vi` | Hai ngôn ngữ | Lặp lại y hệt `vi_vi` | Việt | 322 |

- Cùng 5 mô hình (cùng mã Ollama), cùng 642 câu và cùng cài đặt như nghiên cứu 1. Tổng 22.500 câu trả lời. Sáu điều kiện sau dùng chung một nửa số câu, chọn ngẫu nhiên cố định.
- Thứ tự hiện hai ngôn ngữ đảo ngược so với nghiên cứu 1 cho từng câu. Nhờ vậy kiểm tra được chênh lệch đi theo thứ tự hiển thị hay đi theo nhóm câu hỏi.
- `doi_*` cho biết chỉ đổi câu chữ, không đổi ngôn ngữ, thì con số xê dịch bao nhiêu. `lap_*` cho biết riêng máy chạy song song gây xê dịch bao nhiêu.
- Lưu toàn bộ lời giải thích.

## Kiểm định chính, định trước

Độ tự tin tính trên mọi câu, không lọc theo đúng sai. Trung bình 5 mô hình với trọng số bằng nhau, sai số gom cụm theo câu, hiệu chỉnh Holm cho bốn kiểm định.

| Mã | So sánh | Câu hỏi |
| --- | --- | --- |
| P1 | [(vi_vi + en_vi) − (vi_en + en_en)] / 2 | Việc yêu cầu trả lời bằng tiếng Việt có tác động không? |
| P2 | [(vi_vi + vi_en) − (en_vi + en_en)] / 2 | Ngôn ngữ của câu lệnh có tác động không? |
| P3 | vi_vi − en_en khi bản Việt trước, trừ đi khi bản Anh trước | Chênh lệch đi theo thứ tự hiển thị (dương) hay đi theo nhóm câu (âm)? |
| P4 | vi_vi − en_en của Llama, trừ trung bình các mô hình khác | Llama có thật sự khác không? |

P1, P2: p Holm < 0,05 là có khác biệt; từ 0,05 trở lên thì gọi là tương đương nếu khoảng tin cậy 90% nằm trong ±5 điểm, còn lại là chưa rõ. P3, P4: có khác biệt hoặc chưa rõ.

Điều kiện đi kèm P1, P2:

- Chỉ gọi là tác động của ngôn ngữ khi tập câu mà mô hình viết đúng ngôn ngữ ở cả bốn điều kiện cũng cho cùng dấu và p < 0,05. Lý do: câu trả lời sai ngôn ngữ làm tác động của P1 rò sang P2.
- Kiểm định các mô hình có giống nhau không. Nếu khác, kết luận trung bình phải đọc cùng kết quả từng mô hình.

Phân tích phụ, chỉ báo ước lượng: câu sai ở cả bốn điều kiện chính, tỷ lệ đúng, độ tự tin trừ tỷ lệ đúng, tương tác, điều kiện một ngôn ngữ, đổi cách diễn đạt và lặp lại (chung và từng mô hình), P3 và P4 tách theo P1 và P2, từng mô hình, bỏ lần lượt từng mô hình, chỉ câu có đáp án đã kiểm, AUROC, tỷ lệ độ tự tin từ 90, xác suất chưa quy về 100, độ dài lời giải thích. Gộp với nghiên cứu 1 để tách tác động của thứ tự hiển thị khỏi khác biệt giữa hai nhóm câu; phần này dùng lại dữ liệu đã xem nên chỉ là phân tích phụ.

## Quy tắc loại và dừng

- Loại mô hình nếu ở bất kỳ điều kiện chính nào thiếu hơn 5% câu trả lời hoặc dưới 80% đúng ngôn ngữ. Cần ít nhất 3 mô hình.
- Mỗi câu thiếu được gọi lại tối đa ba lượt. Khi mọi câu đã được gọi, lệnh `dong` ghi `dong.json`; sau đó không nhận thêm câu trả lời, và chỉ khi đó mới phân tích được.
- Chạy thử: 62 câu cho `en_vi`, `vi_en` và 20 câu cho các điều kiện khác. Chỉ báo số câu trả lời và tỷ lệ đúng ngôn ngữ, không báo chênh lệch.
- Nếu sau chạy thử còn dưới 3 mô hình đạt 80% đúng ngôn ngữ ở điều kiện chéo thì dừng và thiết kế lại, không khóa.
- Chạy trên Kaggle (hai GPU Tesla T4) hoặc Colab (một GPU Tesla T4), nơi nào có GPU trước. Toàn bộ phần chính chỉ chạy ở một nơi. Mỗi mô hình chỉ chạy trên một GPU, với cùng cài đặt như nghiên cứu 1 (Colab, Tesla T4). Nơi chạy được ghi trong nhật ký.
- Máy phải là Tesla T4, đúng phiên bản Ollama và đúng mã mô hình; khác thì mã dừng.
- Mỗi câu trả lời ghi mã của bản thiết kế. Đổi bất kỳ tệp nào đã khóa sẽ thành bản khác, không trộn được.

## Giới hạn biết trước

- Dùng lại câu hỏi và mô hình của nghiên cứu 1, nên đây là kiểm tra lại trên cùng bộ câu, không phải trên câu mới.
- P3 và P4 được nêu ra sau khi xem nghiên cứu 1; nghiên cứu 2 kiểm định chúng trên câu trả lời mới.
- P2 chỉ đo một câu lệnh lặp lại hai lần trong lời nhắc vẫn còn hai ngôn ngữ, không đo "ngôn ngữ của cả lời nhắc". Điều kiện `don_*` đổi cùng lúc câu hỏi, hướng dẫn và câu trả lời.
- Mỗi ngôn ngữ chỉ có một cách diễn đạt khác.
- Khung lời nhắc hai ngôn ngữ luôn đặt tiếng Anh trước.
- Vẫn là năm mô hình nhỏ, bản nén 4-bit, nhiệt độ 0.

## Khả năng phát hiện

Mô phỏng 700 lần mỗi tình huống, độ phân tán lấy từ nghiên cứu 1, đã hiệu chỉnh Holm. Khi không có tác động nào, 4,4% số lần báo nhầm ít nhất một kiểm định.

| Tình huống giả định | P1 | P2 | P3 | P4 |
| --- | ---: | ---: | ---: | ---: |
| Chênh lệch như nghiên cứu 1, chia đều cho câu lệnh và câu trả lời, thứ tự 1,8 điểm | 68% | 71% | 80% | 100% |
| Toàn bộ do ngôn ngữ trả lời, thứ tự 1,8 điểm | 100% | 5% | 75% | 100% |
| Toàn bộ do ngôn ngữ câu lệnh, thứ tự 0,9 điểm | 2% | 100% | 21% | 100% |

Cột P2 ở dòng hai và cột P1 ở dòng ba là tỷ lệ báo nhầm, vì ở đó không có tác động. Nếu tác động thật của thứ tự hiển thị chỉ bằng một nửa nghiên cứu 1, P3 khó phát hiện.

## Chạy

1. `python chay.py thu`, rồi `python phan_tich.py thu`.
2. `python chay.py khoa`, rồi công khai `lock.json` trước khi chạy phần chính.
3. `python chay.py chinh` cho từng nhóm mô hình, rồi `python chay.py dong`.
4. `python phan_tich.py chinh`.

Sổ Kaggle và sổ Colab làm sẵn các bước này.

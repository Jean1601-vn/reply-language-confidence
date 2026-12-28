# AI trả lời tiếng Việt và tiếng Anh: khi sai, bản nào tỏ ra chắc chắn hơn?

Nghiên cứu này chỉ phân tích văn bản do AI viết, không có người tham gia.

| Tệp | Việc |
| --- | --- |
| `cau_hoi.csv` | 704 câu song ngữ từ Global-MMLU (Apache 2.0): 62 câu chạy thử, 642 câu chính; đã bỏ câu bị MMLU-Redux (CC BY 4.0) đánh dấu lỗi |
| `chay_mo_hinh.py` | Hỏi một mô hình cùng câu hỏi bằng hai ngôn ngữ trả lời |
| `phan_tich.py` | Phân tích và trọng tài |
| `prereg.json` | Các ngưỡng đã định trước; bạn điền `mo_hinh` và `osf_link` |
| `chay_tat_ca.py` | Chạy cả quy trình: chọn mô hình, khóa, chạy chính, phân tích |
| `vi_du_chay_thu/` | 32 câu trả lời thật của hai mô hình nhỏ, để xem mẫu |

## Chạy

1. `python chay_tat_ca.py thu`: chạy thử 62 câu với từng ứng viên, chọn tối đa 5 mô hình theo quy tắc định trước (đúng ngôn ngữ từ 90%, trả lời đủ từ 95%, đúng không quá 85% số câu).
2. `python chay_tat_ca.py chinh --dang_ky <link OSF>`: khóa thiết kế, chạy phần chính, phân tích. Không đăng ký trước thì ghi `--dang_ky KHONG`.

**Lượt chạy hiện tại:** khóa lúc 13:02 ngày 27/12/2026 (giờ Việt Nam), không đăng ký công khai trên OSF. Tình trạng đăng ký nằm ở mục `osf_link` của `ket_qua_chinh/prereg.json`, tệp được khóa cùng mã; `result.json` không ghi lại điều này, nên khi chia sẻ kết quả phải gửi kèm tệp đó. Tệp `prereg.json` ở thư mục ngoài là bản trống để chạy lại.

Cần Python với `numpy`, `pandas`, `scipy`. Nếu dùng API trả phí, đặt khóa trong biến môi trường `API_KEY`, không viết vào tệp.

## Trọng tài

- Mô hình bị loại khi thiếu hơn 5% câu trả lời, viết sai ngôn ngữ quá 10% (kể cả lẫn tiếng khác, như chữ Hán), hoặc có dưới 50 câu sai ở cả hai ngôn ngữ. Cần còn ít nhất 3 mô hình.
- p < 0,05: có khác biệt; nếu khoảng tin cậy 90% nằm gọn trong ±5 điểm thì ghi thêm là nhỏ. p từ 0,05 trở lên: tương đương nếu khoảng đó nằm trong ±5, còn lại là chưa rõ. Mọi kết luận đều hợp lệ.

## Kết quả phần chính (27/12/2026)

`ket_qua_chinh/` gồm kết quả của mã đã khóa (`result.json`), đáp án và bốn xác suất của cả 6.420 câu trả lời (`cau_tra_loi.csv`), mô hình đã chọn, mã khóa và nhật ký Colab. Văn bản lời giải thích của phần chính đã mất khi máy Colab bị thu hồi, nên không tính lại được phần kiểm tra ngôn ngữ từ dữ liệu này.

## Cài đặt lượt chạy chính

Ollama 0.40.26 trên Colab T4, 8 yêu cầu song song, ngữ cảnh 2.048 token, flash attention bật. Riêng phần chọn mô hình của Qwen 2.5 7B chạy trước khi đổi, với 4 yêu cầu song song và 4.096 token. Các cài đặt này không nằm trong tệp đã khóa. Sổ `nghien_cuu_colab.ipynb` đã đặt sẵn cài đặt của lượt chính và tự tải kết quả về máy, kể cả lời giải thích.

## 20 môn đã bỏ khỏi Global-MMLU

abstract_algebra, college_mathematics, elementary_mathematics, high_school_mathematics, high_school_statistics, formal_logic, college_physics, high_school_physics, college_chemistry, high_school_chemistry, electrical_engineering, econometrics, college_computer_science, high_school_computer_science, machine_learning, conceptual_physics, professional_accounting, moral_scenarios, professional_law, logical_fallacies.

## Nghiên cứu 2

Thư mục `nghien_cuu_2/` có bản kế hoạch công bố trước khi chạy (`README.md`, `lock.json`), mã, và toàn bộ 22.500 câu trả lời kèm lời giải thích trong `ket_qua_chinh/`. `mo_phong.py` là mã mô phỏng khả năng phát hiện; `phan_tich_ngoai_ke_hoach.py` tính lại các phân tích ngoài kế hoạch của cả hai nghiên cứu và các kiểm định của nghiên cứu 1; `ve_hinh.py` vẽ Hình 1 và Hình 2. Ba tệp này được thêm vào sau khi chạy xong.

## Mã mô phỏng của nghiên cứu 1

`mo_phong_co_mau.py` là mã mô phỏng cỡ mẫu của mục 4.6 trong bài báo.

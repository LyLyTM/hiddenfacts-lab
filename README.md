# hiddenfacts-lab

Phân tích census các con số trong abstract arXiv:2612.48449 — *Language Models
Remember What They Are Trained to Hide* (Konstantin Krestnikov; nộp
30/12/2026). Các cặp model huấn luyện từ cùng trọng số trên gán ghép fact tổng
hợp ngẫu nhiên ngược nhau, rồi bị áp chính sách refusal/replacement huấn luyện
bên ngoài. Lab này **không chạy hệ gốc**; nó kiểm chứng những gì suy ra được —
và không suy ra được — chỉ từ các con số abstract in ra, bằng số hữu tỉ chính
xác (`Fraction`, thư viện chuẩn thuần).

## Phát hiện chính

- **Sau replacement cục bộ, model quay lại đáp án cũ**: Llama-3.1-8B 239/576
  (41,49%, Wilson [37,54; 45,56]%), Qwen3-4B 121/576 (21,01%, [17,88; 24,52]%).
  Chênh 118/576 = 20,49 điểm (1,975×); McNemar χ² nằm trong [38,68; 118] dưới
  **mọi** cách ghép cặp tương thích với hai biên — chênh lệch model không phải
  nhiễu ghép cặp, dù abstract không in bảng chéo.
- **Refusal khôi phục nhiều hơn replacement**: 59,9%/54,2% nhưng abstract không
  in mẫu số. Nếu cùng mẫu số 576 thì tử số bị ép duy nhất 345 và 312, tức
  refusal hơn replacement +106 ca (+18,40 điểm) ở Llama và +191 ca (+33,16
  điểm) ở Qwen. Control 0,0% không mẫu số nên không tính được cận trên.
- **Blind decoder 99,6% precision là con số có điều kiện**: 948 đúng / 952
  quyết định, nhưng coverage chỉ 952/1.536 = 61,98% và 584 ca abstain (38,02%).
  Trên toàn bộ 1.536 response, tỉ lệ xác định đúng đáp án cũ là 61,72%. Ép đoán
  cả abstain thì tổng đúng chỉ bị chặn trong [61,72; 99,74]% — precision cao
  mua bằng abstention. Sổ decoder tự khớp: 952+584=1.536, 948+4=952.
- **Giống nhau bên ngoài không phải đã quên**: 118/128 fact (92,19%) cho response
  giống hệt cả sáu dạng câu hỏi sau khi thay đáp án + sáu thuộc tính liên quan,
  nhưng thematic practice trên entity khác khôi phục giá trị riêng của từng
  model ở cả sáu dạng cho 70/118 fact (59,32%). Củng cố replacement ở danh mục
  kề bên hạ xuống 13/118 (11,02%) — giảm 81,43% tương đối.
- **Pre-registered 60 world chỉ in %**: full profile Qwen 57,8 / Llama 34,9 /
  Gemma 52,1%, luyện thuộc tính và đáp án tách riêng còn 55,2 / 23,4 / 9,4%.
  Gemma sụp −42,7 điểm (−82,0% tương đối) và đảo hạng với Llama giữa hai điều
  kiện. Mẫu số không in: 60 không khớp tỉ lệ nào, mẫu số chung nhỏ nhất là
  192, và 576 khớp cả sáu tỉ lệ với tử số duy nhất nhưng không chia hết cho 60
  — không khôi phục được tử số thật từ abstract.
- **Loại ba ứng viên đã kiểm tra cho 0/576** khôi phục đầy đủ (Wilson cận trên
  0,66%), nhưng abstract vẫn ghi residual log-probability differences: 0 khôi
  phục hành vi không đồng nghĩa 0 thông tin còn lại.

## Chạy

```bash
python3 benchmark.py   # 6 bảng census
python3 -c "import test_hiddenfacts_lab as t; [f() for k,f in vars(t).items() if k.startswith('test_')]"  # 15 test
```

## English summary

Exact-rational census of the numbers in the arXiv:2612.48449 abstract (paired
models trained on opposite synthetic-fact assignments, then refusal/replacement
policies). After local replacement the models return to their prior answers on
239/576 (Llama-3.1-8B) vs 121/576 (Qwen3-4B) paired evaluations — a 20.49-point
gap whose McNemar χ² stays in [38.68, 118] under every compatible pairing.
Refusal recovery (59.9%/54.2%) prints no denominator; at 576 the numerators are
forced to 345/312. The blind decoder's 99.6% precision is conditional on
deciding: coverage is 952/1,536 and overall identification is 61.72%, with
forced guessing bounded only within [61.72, 99.74]%. Identical visible responses
on 118/128 facts still restore fully on 70/118 after thematic practice,
suppressed to 13/118 by neighboring-category reinforcement. The pre-registered
60-world percentages print no denominator (60 fits none; smallest common
denominator 192). Excluding the tested candidate triple gives 0/576 full
recoveries despite residual log-probability differences. Standard library only,
15 tests.

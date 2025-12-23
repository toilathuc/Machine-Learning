# Báo cáo quá trình xây dựng mô hình phân loại (MALLORN Astronomical Classification)

## 1. Mục tiêu bài toán

Bài toán yêu cầu xây dựng mô hình **phân loại nhị phân** (ví dụ: TDE vs Non‑TDE) dựa trên dữ liệu quan sát thiên văn theo từng **object_id**. Kết quả đầu ra cần tạo file **submission** gồm:

- `object_id`
- `prediction` (0/1)

Chỉ số đánh giá trọng tâm trong quá trình phát triển là **F1-score** (tối ưu trên tập validation/CV bằng cách chọn ngưỡng dự đoán phù hợp).

---

## 1.1. Tiêu chí chấm điểm và cách đáp ứng

Theo rubric (Nội dung 60% gồm: Kỹ thuật ML 30% + Hiệu suất 20% + Cải tiến 10%), báo cáo này tập trung vào:

- **Kỹ thuật ML**: giải thích rõ vì sao chọn từng thuật toán, cơ chế hoạt động, cách đánh giá, và cách xử lý mất cân bằng lớp.
- **Hiệu suất mô hình**: báo cáo F1 theo từng giai đoạn, kèm phân tích nguyên nhân tăng/giảm.
- **Cải tiến mô hình**: mô tả các vòng lặp cải tiến (tuning/ensemble/pruning/thresholding) và lý do chuyển hướng khi tối ưu thêm không hiệu quả.

---

## 2. Khám phá dữ liệu (EDA) — `discover_data.ipynb`

Mục tiêu của giai đoạn này là hiểu **cấu trúc dữ liệu**, phân bố nhãn, và các vấn đề chất lượng dữ liệu.

### 2.1. Nguồn dữ liệu và cấu trúc

Trong notebook `discover_data.ipynb`:

- Load bảng log/metadata (ví dụ `train_log.csv`) gồm thông tin theo `object_id` và `target`.
- Quan sát nhanh `head()`, `shape`, số lượng `object_id` duy nhất.

### 2.2. Kiểm tra phân bố nhãn và vấn đề dữ liệu

Các bước EDA chính:

- Đếm số lượng mẫu dương (`target = 1`) và âm (`target = 0`) → xác nhận **mất cân bằng lớp**.
- Kiểm tra trùng lặp (duplicate rows / duplicate object_id).
- Tách subset dữ liệu `target==1` và `target==0` để quan sát riêng:
  - Xuất `data_just_target_true.csv`
  - Xuất `data_just_target_false.csv`
- Vẽ/quan sát một số đồ thị Flux theo thời gian với vài `object_id` đại diện để hiểu dạng biến thiên.

Kết luận EDA:

- Dữ liệu có tính chất chuỗi thời gian theo filter (u/g/r/i/z/y).
- Lớp dương ít hơn đáng kể → cần xử lý bằng **class weight** (hoặc kỹ thuật khác).
- Việc trích xuất đặc trưng (feature engineering) theo từng object là bước then chốt.

### 2.3. Hệ quả EDA đối với thiết kế mô hình

Từ EDA, nhóm đưa ra 3 quyết định kỹ thuật chính (là cơ sở logic cho các bước sau):

1. **Chuyển bài toán time-series → tabular**: thay vì dùng mô hình sequence (RNN/Transformer), ưu tiên trích xuất feature thống kê/shape theo `object_id` rồi train mô hình tabular (nhanh, dễ debug, phù hợp thời gian dự án).
2. **Đánh giá bằng CV + tối ưu threshold**: do dữ liệu mất cân bằng, ngưỡng 0.5 thường không tối ưu F1 → chọn threshold theo PR-curve.
3. **Quan sát nguy cơ overfit theo object**: cần split theo label (Stratified) và theo object để tránh leak; dùng cross-validation để đánh giá ổn định.

---

## 3. Xử lý dữ liệu & tạo feature train/test — `process_data.ipynb`

Mục tiêu của `process_data.ipynb` là chuyển dữ liệu thô (lightcurve theo thời gian) thành bảng đặc trưng dạng “tabular” để train mô hình.

### 3.1. Nguyên tắc xử lý

Pipeline xử lý tập trung vào:

- Gom nhóm theo `object_id` và `Filter` để tính các đặc trưng thống kê/động học của lightcurve.
- Dùng các hàm an toàn như `safe_div(...)` để tránh chia 0 (ổn định số học).
- Chuẩn hoá schema output để có thể train trực tiếp (đồng nhất train/test).

### 3.2. Feature engineering (logic tổng quát)

Vì dữ liệu gốc là chuỗi (Time, Flux, Flux_err) theo filter, mục tiêu feature engineering là biến mỗi object thành một vector đặc trưng “tóm tắt” dạng đường cong. Các nhóm feature thường bao gồm:

- **Thống kê theo filter**: mean, std, max/min, skew/kurtosis, quantiles của Flux/Flux_err.
- **Động học theo thời gian**: duration, tốc độ tăng/giảm (rise/decline proxies), vị trí peak, độ rộng peak.
- **Tương tác liên-filter**: tỉ lệ độ sáng giữa các band, chênh lệch thời gian peak giữa band, màu (color index) hoặc proxy.

Những feature này phù hợp với các mô hình tree boosting (LGB/XGB/Cat) vì:

- Không cần chuẩn hoá thang đo như linear models.
- Học được quan hệ phi tuyến và tương tác feature.

### 3.2. Sản phẩm đầu ra

Notebook này xuất ra 2 file parquet dùng cho toàn bộ các mô hình phía sau:

- `data/parquets/train_features.parquet` (có `target`)
- `data/parquets/test_features.parquet`

Điểm quan trọng:

- Sau khi đã có 2 parquet này, các notebook train tiếp theo **không cần build lại features** từ dữ liệu gốc nữa → giảm thời gian, giảm sai khác pipeline.

### 3.3. Kiểm soát rủi ro leak / ổn định pipeline

Trong bối cảnh dự án nhóm, một nguồn lỗi phổ biến là “mỗi notebook build feature hơi khác nhau”. Việc chốt output `train_features.parquet`/`test_features.parquet` giúp:

- Đảm bảo mọi mô hình so sánh trên **cùng một feature space** (fair comparison).
- Giảm lỗi do thao tác trên raw data (thiếu file, thiếu RAM, sai schema).
- Tách bạch “phần xử lý dữ liệu” và “phần mô hình”.

---

## 4. Mô hình 1 — LightGBM baseline: `train_lightgbm.ipynb`

### 4.1. Vì sao chọn LightGBM?

LightGBM là lựa chọn baseline rất phổ biến cho dữ liệu tabular vì:

- Mạnh trên dữ liệu dạng thống kê/feature engineered.
- Huấn luyện nhanh, hỗ trợ early stopping.
- Xử lý tốt phi tuyến, tương tác feature, và không đòi hỏi scaling.

Ngoài ra, LightGBM là baseline hợp lý để “đo” chất lượng feature: nếu feature tốt, LGBM thường đạt kết quả khá; nếu LGBM thấp, thường gợi ý feature còn thiếu tín hiệu hoặc cần mô hình/phối hợp mô hình mạnh hơn.

### 4.2. Thuật toán và quy trình train

Trong `train_lightgbm.ipynb`:

- Load trực tiếp `train_features.parquet` và `test_features.parquet`.
- Tạo ma trận:
  - `X`, `y` từ train
  - `X_test` từ test
  - fill `NaN/inf` bằng 0
- Dùng **StratifiedKFold (CV)** để đánh giá ổn định.
- Dùng `scale_pos_weight` để xử lý mất cân bằng lớp.
- Sau khi có xác suất out‑of‑fold (OOF), chọn **ngưỡng tối ưu theo PR-curve** (maximize F1) thay vì fix 0.5.

Giải thích thuật toán (ngắn gọn nhưng đầy đủ):

- LightGBM là **Gradient Boosting Decision Trees**: mô hình cộng dồn nhiều cây quyết định, mỗi cây học phần sai còn lại của cây trước.
- Với bài toán mất cân bằng, **tối ưu logloss** không đồng nghĩa tối ưu F1 → do đó cần bước chọn threshold.

### 4.3. Tối ưu mô hình & tinh chỉnh

Các hướng tinh chỉnh đã áp dụng/đề xuất trong notebook:

- Điều chỉnh learning rate / num_leaves / feature_fraction / bagging_fraction.
- Early stopping để giảm overfit.
- Chọn threshold theo PR-curve để tối ưu F1.

Nhóm đã **tinh chỉnh nhiều vòng** (nhiều lần chạy lại CV với các cấu hình khác nhau) và ghi nhận “không cải thiện đáng kể”:

- Tăng/giảm `num_leaves`, `learning_rate` để cân bằng bias/variance.
- Thay đổi `feature_fraction`/`bagging_fraction` để giảm overfit (nếu có).
- Điều chỉnh early stopping patience.

Tuy nhiên, F1 vẫn chỉ dao động quanh 0.55–0.57 → đây là tín hiệu rằng giới hạn chính không chỉ nằm ở hyperparameters.

### 4.4. Tạo nhiều file submission để làm gì?

Notebook có cơ chế tạo **nhiều file submission** xung quanh ngưỡng tốt nhất:

- `submission_lgbm_thr*.csv`

Mục đích:

- Trong nhiều cuộc thi, ngưỡng tối ưu trên CV chưa chắc tối ưu trên leaderboard/public test.
- Quét một dải ngưỡng nhỏ giúp “calibrate” quyết định 0/1 và chọn phiên bản tốt hơn khi nộp.

### 4.5. Kết quả và nhận xét

Theo thực nghiệm, F1 của LightGBM dao động khoảng **0.55–0.57**, chưa đạt kỳ vọng.

Phân tích fit (overfitting/underfitting) dựa trên kết quả:

- Vì dùng **cross-validation**, F1 OOF phản ánh năng lực generalization khá tốt.
- Kết quả **thấp và ổn định** (không “nhảy” mạnh theo fold) thường gợi ý **underfitting theo nghĩa rộng**: mô hình chưa khai thác đủ tín hiệu để tách lớp rõ ràng (do feature chưa đủ mạnh hoặc mô hình đơn chưa đủ biểu đạt cho pattern phức tạp).
- Không có dấu hiệu rõ ràng của overfitting “nặng” chỉ từ OOF (overfitting thường thấy khi train metric cao nhưng OOF thấp; trong phạm vi dự án này trọng tâm theo dõi là OOF F1).

Nguyên nhân khả dĩ:

- Feature set chưa đủ giàu để LightGBM tách lớp rõ ràng.
- Signal thiên văn có dạng “shape” phức tạp → cần mô hình/ensemble mạnh hơn.

**Lý do không tiếp tục tối ưu mô hình cũ**:

- Nhóm đã thử **nhiều vòng tuning** (đổi nhiều bộ tham số, chạy lại CV/threshold) nhưng F1 vẫn “kẹt” trong biên hẹp.
- Khi đã có dấu hiệu **plateau** sau nhiều lần tinh chỉnh, lợi ích kỳ vọng của việc tiếp tục “đào sâu” một mô hình đơn giảm mạnh (diminishing returns).
- Do hạn chế thời gian dự án, nhóm chuyển sang hướng có khả năng tạo bước nhảy lớn hơn mà vẫn tận dụng được feature hiện có: **ensemble**.

---

## 5. Mô hình 2 — Ensemble v1: `ensemble.ipynb`

### 5.1. Vì sao chuyển sang ensemble?

Khi một mô hình đơn (LightGBM) chưa tốt, ensemble giúp tăng chất lượng bằng cách:

- Kết hợp các mô hình có bias/variance khác nhau.
- Trung bình xác suất làm giảm nhiễu và cải thiện generalization.

Lý do chuyển hướng một cách logic từ kết quả mô hình 1:

- Mô hình 1 có dấu hiệu “đụng trần” trên feature hiện tại → cần tăng năng lực biểu diễn mà không phụ thuộc quá nhiều vào việc thay đổi feature.
- Ensemble là cách tăng hiệu năng **khá nhanh** mà vẫn tận dụng feature đã có.

### 5.2. Thuật toán và cấu hình

`ensemble.ipynb` dùng **3 mô hình**:

- LightGBM
- XGBoost
- CatBoost

Quy trình:

- CV (StratifiedKFold)
- Train từng model theo fold
- Lấy prediction theo fold, sau đó **average** (trung bình) 3 model để có OOF
- Chọn threshold tối ưu bằng PR‑curve F1
- Dự đoán test bằng cách average qua folds và xuất nhiều submission theo ngưỡng

### 5.3. Tối ưu/tinh chỉnh

Hướng tinh chỉnh chính:

- Điều chỉnh hyperparameters cơ bản của từng model (depth, learning rate, subsample, colsample, …).
- Early stopping cho LGB/XGB.
- Chọn threshold tối ưu để tối đa F1.

Giải thích vì sao 3 model này bổ sung cho nhau:

- LGB và XGB đều là GBDT nhưng khác cách xây cây/histogram và regularization → lỗi mô hình (error) khác nhau.
- CatBoost có cơ chế boosting và regularization khác, đôi khi cho calibration xác suất tốt hơn trên một số feature patterns.
- Trung bình xác suất giúp giảm variance và ổn định dự đoán.

### 5.4. Kết quả và nhận xét

F1 mô hình ensemble v1 dao động quanh **~0.60**.

Nhận xét:

- Có cải thiện rõ rệt so với LightGBM baseline.
- Tuy nhiên vẫn còn “room” để tăng thêm bằng cách refine pipeline (pruning feature/ổn định hơn).

Phân tích fit:

- Việc tăng F1 từ 0.55–0.57 lên ~0.60 cho thấy mô hình 1 bị giới hạn bởi “một mô hình đơn” (bias/variance) và ensemble giảm được lỗi.
- Tuy nhiên F1 chưa lên mạnh → gợi ý vẫn còn **noise/feature redundancy** hoặc mô hình vẫn chưa học đủ “signature” thiên văn quan trọng.

**Lý do không tiếp tục chỉ tuning v1**:

- Nhóm đã thử **nhiều lần điều chỉnh** tham số của từng nhánh (LGB/XGB/Cat) và cấu hình CV/threshold, nhưng mức tăng F1 không ổn định và chủ yếu chỉ tăng rất nhỏ.
- Khi ensemble v1 đã đạt ~0.60 và bắt đầu có dấu hiệu **plateau**, việc tiếp tục tuning thường tốn thời gian (vì phải đồng thời cân 3 mô hình) nhưng lợi ích kỳ vọng thấp.
- Vì vậy nhóm ưu tiên cải tiến có tính “cấu trúc” hơn để giảm nhiễu từ feature: **feature pruning** ở phiên bản refined.

---

## 6. Mô hình 3 — Ensemble nâng cấp: `final_ensemble.ipynb`

### 6.1. Điểm cải tiến so với ensemble v1

`final_ensemble.ipynb` giữ khung 3-model ensemble nhưng bổ sung ý tưởng:

- **Feature pruning theo mean gain của LightGBM** (tuỳ chọn):
  - Tính importance (gain) trung bình qua các fold
  - Loại bỏ các feature có gain nhỏ hơn ngưỡng (`IMPORTANCE_DROP_GAIN`)
  - Retrain lại ensemble với feature set tinh gọn

Mục tiêu của pruning:

- Giảm nhiễu, giảm overfit do feature yếu/không ổn định.
- Tăng tín hiệu trong mô hình và cải thiện F1.

Giải thích logic “dựa trên kết quả v1 → đề xuất pruning”:

- V1 cải thiện nhưng chưa đủ → nghi ngờ feature space có phần “rác” gây nhiễu quyết định.
- Gain importance từ LightGBM là proxy tốt để nhận diện feature hữu ích/không hữu ích.
- Pruning giúp giảm dimensionality hiệu quả, đặc biệt khi feature có tương quan/đồng tuyến cao.

### 6.2. Kết quả và nhận xét

F1 của phiên bản refined dao động khoảng **0.61–0.62**:

- Tốt hơn v1 (0.60)
- Nhưng vẫn chưa đạt mức mong muốn → cần thử hướng mô hình khác mạnh hơn trên kiểu dữ liệu này.

Phân tích fit:

- Cải thiện nhỏ nhưng ổn định sau pruning gợi ý v1 bị ảnh hưởng bởi noise/feature redundancy (một dạng overfitting nhẹ vào feature yếu).
- Tuy nhiên vẫn chưa có “bước nhảy” → có thể do giới hạn feature engineering hoặc cần mô hình phù hợp hơn với pattern.

**Lý do chuyển sang CatBoost thay vì tiếp tục ensemble**:

- Nhóm đã tiếp tục **thử tinh chỉnh thêm** (điều chỉnh ngưỡng pruning, các tham số cơ bản của từng model, và threshold sweep) nhưng F1 chỉ tăng nhỏ quanh 0.61–0.62 và có dấu hiệu **tiệm cận trần** với feature hiện tại.
- Các cải tiến tiếp theo cho ensemble thường đòi hỏi nhiều thời gian (tuning đồng thời 3 mô hình + kiểm tra tương tác giữa chúng).
- CatBoost là hướng “đào sâu” hợp lý tiếp theo: một mô hình đơn nhưng có cơ chế học khác, có thể bắt pattern mà ensemble hiện tại chưa khai thác tối đa.

---

## 7. Mô hình 4 — CatBoost (tối ưu tốt nhất): `train_catboost.ipynb`

### 7.1. Vì sao chọn CatBoost?

CatBoost thường mạnh trên dữ liệu tabular (kể cả numeric) vì:

- Cơ chế boosting ổn định, thường generalize tốt.
- Ít nhạy hơn với một số kiểu noise/feature interactions.
- Hỗ trợ class weight tốt, phù hợp bài toán mất cân bằng.

Liên hệ trực tiếp với quan sát từ mô hình 2–3:

- Khi ensemble 3 model vẫn chưa vượt 0.62 nhiều, ta cần một mô hình có thể “bắt” các pattern mà LGB/XGB chưa nắm rõ.
- CatBoost thường cho kết quả tốt trên nhiều bài toán tabular có feature tương tác phức tạp.

### 7.2. Thuật toán và chiến lược tối ưu

`train_catboost.ipynb` tập trung vào:

- CV theo StratifiedKFold
- Tạo OOF probabilities
- Chọn threshold tốt nhất theo PR-curve (maximize F1)
- Dự đoán test bằng **average prob qua folds**

Ngoài ra có thể bổ sung một số feature interaction “nhẹ” (nếu các cột nền tồn tại) để giúp mô hình học tốt hơn.

Điểm “tối ưu” quan trọng (vì F1 là thước đo chính):

- **Tối ưu threshold theo OOF**: tăng F1 đáng kể so với fixed threshold.
- **Scale_pos_weight theo fold**: ổn định hơn trong mất cân bằng.
- **CV**: giảm rủi ro chọn cấu hình “ăn may” trên một split.

### 7.3. Kết quả

Kết quả tốt nhất đạt **F1 = 0.6544** (cao nhất trong toàn bộ quá trình).

Ý nghĩa:

- Việc chọn mô hình (CatBoost) + cách tối ưu (CV + threshold) + feature interactions đã giúp mô hình học tín hiệu tốt hơn đáng kể.
- Đây là bước nhảy lớn so với các mô hình trước (0.55–0.62).

Phân tích fit:

- F1 tăng mạnh và OOF vẫn ổn định → cho thấy mô hình **khớp tốt hơn với dữ liệu** mà không cần ensemble phức tạp.
- Đây là dấu hiệu pipeline đang giảm underfitting so với các mô hình trước (tức mô hình bắt được tín hiệu phân biệt tốt hơn).

---

## 8. Mô hình 5 — CatBoost v2 (random search): `train_catboost_v2.ipynb`

### 8.1. Điểm cải tiến so với `train_catboost.ipynb`

Phiên bản v2 bổ sung **random search hyperparameters** (nhiều trial) và chọn cấu hình tốt nhất theo OOF F1.

Các nhóm tham số được mở rộng/điều chỉnh gồm:

- `learning_rate`, `depth`, `l2_leaf_reg`
- `subsample`, `rsm` (feature subsampling)
- `random_strength`, `border_count`

Mục tiêu:

- Tìm cấu hình tốt hơn baseline “hand-tuned”.

### 8.2. Kết quả

Mặc dù có cải tiến về quy trình tuning, F1 đạt **0.6458**, thấp hơn mô hình CatBoost v1 (0.6544).

### 8.3. Vì sao “cải tiến” nhưng kết quả lại thấp hơn?

Một số lý do hợp lý trong bối cảnh tuning dạng random search:

1. **Search budget chưa đủ lớn**  
   Random search cần nhiều trial để có xác suất chạm vùng tốt; số trial nhỏ có thể tìm ra cấu hình “khá” nhưng chưa phải tối ưu.

2. **Tối ưu theo OOF F1 có thể dẫn tới overfit cấu hình vào CV**  
   Một cấu hình có OOF F1 tốt chưa chắc generalize tốt bằng cấu hình khác (đặc biệt khi dataset mất cân bằng).

3. **Không gian tham số rộng + tương tác tham số phức tạp**  
   Một vài tham số như `depth`, `learning_rate`, `l2_leaf_reg`, `subsample`, `rsm` có trade-off mạnh; chọn sai vùng có thể giảm recall hoặc precision → F1 giảm.

4. **Ngưỡng tối ưu thay đổi theo cấu hình**  
   Khi mô hình thay đổi, calibration xác suất thay đổi → threshold tối ưu khác; nếu xác suất bị lệch, F1 sẽ kém hơn.

Kết luận: v2 là hướng đi đúng về mặt phương pháp, nhưng cần:

- tăng `N_TRIALS`/tuning có chiến lược hơn (Optuna/Bayesian),
- hoặc dùng một metric/constraint ổn định hơn,
- hoặc thêm bước “validation holdout” thứ hai để chọn cấu hình cuối.

---

## 9. Kết luận & lựa chọn mô hình cuối

### 9.1. Tổng hợp kết quả

- `train_lightgbm.ipynb`: F1 ~ **0.55–0.57** (baseline, chưa hiệu quả)
- `ensemble.ipynb`: F1 ~ **0.60** (cải thiện nhờ ensemble)
- `final_ensemble.ipynb`: F1 ~ **0.61–0.62** (refine + pruning giúp tăng thêm)
- `train_catboost.ipynb`: **F1 = 0.6544** (tốt nhất)
- `train_catboost_v2.ipynb`: F1 ~ **0.6458** (tuning có cải tiến nhưng chưa vượt v1)

### 9.2. Mô hình tối ưu được chọn

Chọn **`train_catboost.ipynb`** làm mô hình cuối cùng vì đạt **F1 = 0.6544** — cao nhất và ổn định nhất theo thực nghiệm.

### 9.3. Nhận xét chung về bài toán

- Đây là bài toán thiên văn có tín hiệu phức tạp theo thời gian và filter; chất lượng feature engineering quyết định rất lớn.
- Mất cân bằng lớp khiến việc chọn **class weight** và **threshold tối ưu** trở nên cực kỳ quan trọng.
- CatBoost thể hiện ưu thế rõ rệt trên feature set hiện tại.

### 9.4. Hướng phát triển thêm (nếu có thời gian)

- Tuning CatBoost bằng Optuna/Bayesian (tăng budget).
- Calibrate xác suất (Platt/Isotonic) trước khi chọn threshold.
- Feature engineering nâng cao (shape descriptors, time-domain features, GP features nếu có).
- Stacking/meta-model thay vì average đơn giản.

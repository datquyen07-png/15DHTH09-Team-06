MACHINELEARNING_DIABETES
README – Hướng dẫn thực hiện dự án từ B1 đến B7 và chạy ứng dụng
1. Giới thiệu dự án
Tên dự án: MachineLearning_Diabetes
Bộ dữ liệu: Pima Indians Diabetes Database (diabetes.csv).

Mục tiêu: Thực hiện quy trình Machine Learning gồm tìm hiểu dữ liệu, khám phá dữ liệu, tiền xử lý, xây dựng thuật toán phân loại, giảm chiều dữ liệu, đánh giá mô hình, gom cụm và triển khai ứng dụng minh họa.

Bộ dữ liệu gốc thường có 768 dòng, 8 thuộc tính đầu vào và 1 thuộc tính mục tiêu Outcome.
Thuộc tính	Ý nghĩa
Pregnancies	Số lần mang thai
Glucose	Nồng độ glucose
BloodPressure	Huyết áp
SkinThickness	Độ dày nếp gấp da
Insulin	Chỉ số insulin
BMI	Chỉ số khối cơ thể
DiabetesPedigreeFunction	Chỉ số tiền sử gia đình liên quan đến tiểu đường
Age	Tuổi
Outcome	Nhãn mục tiêu: 0 hoặc 1
- Outcome = 0: mẫu thuộc nhóm không mắc bệnh theo nhãn dữ liệu.
- Outcome = 1: mẫu thuộc nhóm mắc bệnh theo nhãn dữ liệu.
Kết quả dự đoán chỉ phục vụ mục đích học tập, không thay thế chẩn đoán y khoa.
2. Cấu trúc thư mục dự án
Cấu trúc dưới đây mô tả các thành phần của dự án. Tên file B1, B2 và file khởi chạy ứng dụng cần đối chiếu với gói dự án thực tế nếu khác tên.
MachineLearning_Diabetes/
│
├── data/
│   └── diabetes.csv
│
├── analysis/
│   ├── B1_...ipynb
│   ├── B2_...ipynb
│   ├── B3_Tien_Xu_Ly_Du_Lieu.ipynb
│   ├── B4_Gaussian_Naive_Bayes.ipynb
│   ├── B5_PCA_Tu_Viet.ipynb
│   ├── B6_Naive_Bayes_Tren_PCA.ipynb
│   └── B7_Gom_Cum_Baseline.ipynb
│
├── models/
│   ├── data_helpers.py
│   ├── naive_bayes.py
│   └── pca_scratch.py
│
├── tests/
│   └── test_naive_bayes.py
│
├── results/
│   └── (CSV, Excel và biểu đồ được tạo sau khi chạy)
│
├── app.py
├── train_model.py
├── run_app.bat
└── README.md
- data: dữ liệu đầu vào.
- analysis: các Jupyter Notebook B1–B7.
- models: mã nguồn thuật toán và hàm hỗ trợ.
- tests: chương trình kiểm thử tự động.
- results: bảng kết quả, file Excel, CSV và biểu đồ.
- app.py: giao diện dự đoán bằng Streamlit.
- train_model.py: chương trình huấn luyện và lưu mô hình nếu gói dự án có file này.
- run_app.bat: file chạy ứng dụng trên Windows nếu gói dự án có file này.
3. Chuẩn bị môi trường
3.1. Phần mềm
- Python.
- Visual Studio Code.
- Extension Python và Jupyter trong VS Code.
3.2. Cài thư viện
Mở Terminal tại thư mục gốc MachineLearning_Diabetes và chạy:
python -m pip install pandas numpy matplotlib seaborn scikit-learn openpyxl jupyter pytest joblib streamlit
3.3. Đặt dữ liệu và mở dự án
Đặt dữ liệu tại data/diabetes.csv. Sau đó mở VS Code → File → Open Folder → chọn thư mục MachineLearning_Diabetes. Mở notebook trong analysis, chọn đúng Python Kernel và chạy các cell từ trên xuống dưới. Không chạy cell ở giữa khi các cell khởi tạo chưa được thực hiện.
4. Hướng dẫn thực hiện từng phần
B1 – Tìm hiểu bộ dữ liệu
Mục tiêu: Hiểu cấu trúc dữ liệu, ý nghĩa các thuộc tính và xác định biến đầu vào, biến mục tiêu.

Các bước:
1. Đọc data/diabetes.csv bằng Pandas.
2. Dùng head() xem một số dòng đầu.
3. Dùng shape kiểm tra số dòng và cột.
4. Dùng info() kiểm tra tên cột, kiểu dữ liệu và giá trị không rỗng.
5. Xác định 8 thuộc tính đầu vào và Outcome là nhãn cần dự đoán.
Ví dụ:
import pandas as pd

df = pd.read_csv("data/diabetes.csv")
print("Kích thước dữ liệu:", df.shape)
display(df.head())
df.info()
Giải thích: B1 giúp xác nhận dữ liệu được đọc đúng và tránh đưa nhầm Outcome vào nhóm thuộc tính đầu vào. Kết quả cần quan sát: kích thước dữ liệu, danh sách cột, kiểu dữ liệu và các bản ghi mẫu.
B2 – Phân tích khám phá dữ liệu (EDA)
Mục tiêu: Khảo sát phân phối, giá trị thiếu, giá trị bất thường và mối quan hệ giữa các thuộc tính.

Các bước:
1. Dùng describe() xem thống kê mô tả.
2. Kiểm tra giá trị thiếu bằng isnull().sum().
3. Kiểm tra số lượng giá trị 0 ở từng thuộc tính.
4. Dùng value_counts() xem phân bố Outcome.
5. Vẽ Histogram để xem phân phối thuộc tính.
6. Vẽ Boxplot để quan sát giá trị nằm xa phần lớn dữ liệu.
7. Vẽ Heatmap tương quan để quan sát mối liên hệ tuyến tính.
Ví dụ:
print(df.describe())
print(df.isnull().sum())
print(df["Outcome"].value_counts())

import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(data=df, x="Outcome")
plt.title("Phân bố nhãn Outcome")
plt.show()
Giải thích: EDA giúp nhận biết dữ liệu có thể mất cân bằng nhãn hay có giá trị bất thường. Không kết luận mô hình tốt chỉ dựa trên Accuracy nếu phân bố nhãn mất cân bằng. Kết quả cần quan sát: bảng thống kê, phân bố nhãn và các biểu đồ. Kết luận phải dựa trên kết quả chạy thực tế.

Ghi chú: Tên notebook B1 và B2 cần được đối chiếu với thư mục analysis thực tế; phần này mô tả nội dung thực hành tương ứng, không khẳng định tên file nguyên bản.
B3 – Tiền xử lý dữ liệu và kiểm tra rò rỉ
Notebook: analysis/B3_Tien_Xu_Ly_Du_Lieu.ipynb

Mục tiêu: Xử lý giá trị không hợp lệ, chia dữ liệu và bảo đảm các tham số tiền xử lý chỉ được học từ Training.
B3.1. Xác định giá trị 0 cần xử lý
Trong bộ dữ liệu gốc, giá trị 0 được xem là dấu hiệu dữ liệu thiếu ở 5 thuộc tính:
Thuộc tính	Số lượng giá trị 0 thường gặp
Glucose	5
BloodPressure	35
SkinThickness	227
Insulin	374
BMI	11
Không thay thế số 0 ở Pregnancies, Age và DiabetesPedigreeFunction, vì đây có thể là giá trị hợp lệ.
B3.2. Tách X và y
X = df.drop(columns=["Outcome"])
y = df["Outcome"]
X chứa 8 thuộc tính đầu vào; y chứa nhãn Outcome.
B3.3. Chia Training và Testing
Dùng Training để học tham số tiền xử lý và huấn luyện mô hình. Testing được giữ riêng để đánh giá trên dữ liệu chưa được dùng khi học. Giữ đúng tỷ lệ chia và random_state được quy định trong notebook để tái lập kết quả.
B3.4. Chuyển số 0 nghi thiếu thành NaN
ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

for col in ZERO_COLS:
    X[col] = X[col].replace(0, np.nan)
B3.5. Điền dữ liệu thiếu bằng Median
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="median")
X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)
Median là trung vị, thường ít bị ảnh hưởng bởi giá trị quá lớn hoặc quá nhỏ. Chỉ fit trên Training; Testing chỉ dùng transform với trung vị đã học.
B3.6. Chuẩn hóa dữ liệu
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)
StandardScaler đưa các thuộc tính về thang đo chuẩn, giúp hạn chế việc thuộc tính có trị số lớn chi phối các thuật toán nhạy với thang đo.
B3.7. Kiểm tra rò rỉ dữ liệu
- Không tính Median từ toàn bộ dữ liệu trước khi chia tập.
- Không fit StandardScaler trên Testing.
- Không sử dụng nhãn Testing để huấn luyện.
- Trong Cross Validation, mỗi fold phải tự fit Imputer và Scaler trên Training của fold đó.
Kết quả cần quan sát: dữ liệu sau tiền xử lý không còn giá trị thiếu ở các cột cần xử lý; thứ tự thuộc tính nhất quán; tham số tiền xử lý chỉ học từ Training.
B4 – Xây dựng Gaussian Naive Bayes
Notebook: analysis/B4_Gaussian_Naive_Bayes.ipynb
Mã nguồn: models/naive_bayes.py
Kiểm thử: tests/test_naive_bayes.py

Mục tiêu: Tự cài đặt Gaussian Naive Bayes và đối chiếu với phiên bản Scikit-learn.
B4.1. Nguyên lý
Gaussian Naive Bayes dựa trên định lý Bayes và giả định mỗi thuộc tính có phân phối Gaussian khi xét theo từng lớp. Các bước chính:
1. Tính xác suất tiên nghiệm của từng lớp.
2. Tính trung bình từng thuộc tính theo từng lớp.
3. Tính phương sai từng thuộc tính theo từng lớp.
4. Tính mật độ xác suất Gaussian.
5. Kết hợp xác suất để tính điểm hậu nghiệm.
6. Chọn lớp có điểm hậu nghiệm cao hơn.
B4.2. Chạy thuật toán tự viết
Notebook sử dụng lớp/hàm trong models/naive_bayes.py. Dữ liệu đầu vào là dữ liệu đã tiền xử lý. Chạy notebook từ trên xuống để nạp dữ liệu, tạo mô hình, huấn luyện và xem dự đoán.
B4.3. Đối chiếu Scikit-learn
from sklearn.naive_bayes import GaussianNB

model = GaussianNB()
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
Hai cách cài đặt cần được đánh giá trên cùng dữ liệu và cùng cách chia tập.
B4.4. Chạy kiểm thử
Tại Terminal ở thư mục gốc:
python -m pytest tests/test_naive_bayes.py -v
Kiểm thử giúp phát hiện lỗi trong các phép tính và hành vi của thuật toán tự viết. Quan sát trạng thái PASSED và nội dung lỗi nếu có.
B5 – Tự xây dựng PCA bằng NumPy
Notebook: analysis/B5_PCA_Tu_Viet.ipynb
Mã nguồn PCA: models/pca_scratch.py

Mục tiêu: Tự cài đặt Principal Component Analysis (PCA) bằng NumPy và kiểm tra phép biến đổi dữ liệu sang các thành phần chính.
B5.1. Chuẩn bị dữ liệu
Sử dụng 8 thuộc tính đầu vào đã xử lý giá trị thiếu và chuẩn hóa. Outcome không được đưa vào phép biến đổi PCA.
B5.2. Tính ma trận hiệp phương sai
Ma trận hiệp phương sai thể hiện mức độ biến thiên và mối quan hệ giữa các thuộc tính.
B5.3. Tính trị riêng và vector riêng
- Vector riêng xác định hướng của thành phần chính.
- Trị riêng cho biết lượng phương sai theo hướng tương ứng.
B5.4. Sắp xếp và chiếu dữ liệu
Sắp xếp trị riêng từ lớn đến nhỏ, sắp xếp vector riêng tương ứng và chiếu dữ liệu lên các hướng thành phần chính để tạo PC1, PC2, ... . B5 giữ đủ 8 thành phần để kiểm tra phép biến đổi PCA đầy đủ; B6 thử giữ từ 1 đến 8 thành phần.
B5.5. Kiểm tra khử tương quan
Notebook kiểm tra trị tuyệt đối lớn nhất ngoài đường chéo của ma trận tương quan trước và sau PCA. Tiêu chí theo notebook: tương quan ngoài đường chéo sau PCA nhỏ hơn 1e-10.
B5.6. Đối chiếu Scikit-learn
So sánh trị riêng của PCA tự viết với PCA trong Scikit-learn. Sai số tối đa theo tiêu chí notebook không vượt 1e-8.
B5.7. Xuất kết quả
- results/B5_Tri_Rieng_PCA.csv
- results/B5_Kiem_Tra_PCA.csv
- results/B5_Ket_Qua_PCA.xlsx
- results/B5_PCA_Phuong_Sai.png
Quan sát hai trị riêng lớn nhất, tỷ lệ phương sai giải thích, biểu đồ phương sai, tương quan trước/sau PCA và sai số so với Scikit-learn.
B6 – Thí nghiệm Naive Bayes trên PCA
Notebook: analysis/B6_Naive_Bayes_Tren_PCA.ipynb

Mục tiêu: Đánh giá Gaussian Naive Bayes khi sử dụng số lượng thành phần chính khác nhau, sau đó so sánh với dữ liệu gốc và LDA.
B6.1. Thiết lập kiểm định chéo
RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=2,
    random_state=42
)
5 fold lặp 2 lần tạo 10 lượt đánh giá. Phân tầng giúp tỷ lệ nhãn 0 và 1 giữa các fold gần với toàn bộ dữ liệu.
B6.2. Tạo 10 cấu hình
1. PCA k = 1.
2. PCA k = 2.
3. PCA k = 3.
4. PCA k = 4.
5. PCA k = 5.
6. PCA k = 6.
7. PCA k = 7.
8. PCA k = 8.
9. Gaussian Naive Bayes trên 8 thuộc tính gốc.
10. Gaussian Naive Bayes trên 1 chiều LDA.
B6.3. Thực hiện từng fold
Với mỗi fold, chia Training/Testing; fit xử lý dữ liệu, Imputer và Scaler trên Training; áp dụng lên Testing; fit PCA hoặc LDA trên Training; huấn luyện Gaussian Naive Bayes; dự đoán và tính Accuracy, F1, AUC. AUC được tính từ xác suất dự đoán lớp 1.
B6.4. Tổng hợp và quy tắc so sánh
Tính trung bình và độ lệch chuẩn của Accuracy, F1 và AUC cho từng cấu hình qua 10 lượt.
abs(mean_F1_A - mean_F1_B) > sqrt(std_A**2 + std_B**2)
Nếu chênh lệch F1 lớn hơn độ lệch chuẩn kết hợp thì ghi Dang_ke_theo_quy_tac. Đây là quy ước so sánh của bài thực hành, không nên diễn giải thành một kiểm định thống kê chính thức.
B6.5. Xuất kết quả
- results/quet_k.csv
- results/B6_Tong_Hop_quet_k.csv
- results/B6_Quy_Tac_Ket_Luan.csv
- results/B6_Ket_Qua_Naive_Bayes_PCA.xlsx
- results/B6_F1_theo_k.png
- results/B6_AUC_theo_k.png
Sau khi chạy, trả lời: k nào có F1 trung bình cao nhất; PCA nào cao hơn NB trên 8 thuộc tính gốc; chênh lệch có đạt quy tắc không; PCA giúp phân loại tốt hơn hay chỉ giảm số chiều. Không kết luận trước khi xem kết quả thực tế.
B7 – K-means và so sánh Baseline
Notebook: analysis/B7_Gom_Cum_Baseline.ipynb

B7 gồm gom cụm K-means, so sánh ba mô hình Baseline và trả lời câu hỏi nghiên cứu.
B7(a). K-means Clustering
Mục tiêu: Khám phá cấu trúc nhóm tự nhiên của dữ liệu mà không đưa Outcome vào quá trình gom cụm.

Các bước:
1. Chỉ lấy 8 thuộc tính đầu vào.
2. Xử lý giá trị 0 nghi thiếu ở 5 cột quy định.
3. Điền giá trị thiếu bằng Median và chuẩn hóa.
4. Thử số cụm k từ 2 đến 8.
5. Tính Inertia và Silhouette.
6. Quan sát Elbow và Silhouette để chọn số cụm.
7. Chạy K-means với số cụm đã chọn.
8. Sau khi gom cụm, dùng Outcome để tính ARI và lập bảng chéo.
   - Elbow: quan sát điểm mà mức giảm Inertia bắt đầu chậm lại.
   - Silhouette: đánh giá độ gắn kết trong cụm và độ tách biệt giữa các cụm.
   - ARI: đo mức độ tương đồng giữa kết quả gom cụm và nhãn tham chiếu Outcome.
Outcome không được dùng để chọn số cụm hoặc huấn luyện K-means. ARI và bảng chéo chỉ dùng sau đó để đánh giá. Không tự gán cụm 0 là “không tiểu đường” hoặc cụm 1 là “tiểu đường”, vì số thứ tự cụm không mang ý nghĩa lớp cố định.
B7(b). So sánh ba Baseline
Mô hình	Ý nghĩa
DummyClassifier	Baseline luôn dự đoán lớp phổ biến
LogisticRegression	Mô hình phân loại hồi quy Logistic
KNeighborsClassifier	Phân loại dựa trên các láng giềng gần nhất
Đánh giá bằng RepeatedStratifiedKFold 5 fold, lặp 2 lần, tổng cộng 10 lượt. Mỗi fold chỉ fit Imputer và Scaler trên Training. Các chỉ số gồm Accuracy, F1-score và ROC-AUC; báo cáo trung bình và độ lệch chuẩn.
B7(c). Trả lời câu hỏi nghiên cứu
Câu hỏi 1: PCA có khử được tương quan không? Dựa vào B5, so sánh tương quan ngoài đường chéo trước và sau PCA. Nếu sau PCA nhỏ hơn 1e-10, dữ liệu thành phần chính đạt tiêu chí không tương quan tuyến tính theo phép kiểm tra của bài.

Câu hỏi 2: Naive Bayes có tốt hơn khi giảm chiều không? Dựa vào B6, so sánh F1 trung bình của PCA k = 1 đến 8 với NB trên 8 thuộc tính gốc và NB trên 1 chiều LDA. PCA khử tương quan không đồng nghĩa chắc chắn làm tăng chất lượng phân loại.
B7.4. Xuất kết quả
- results/B7_Elbow_Silhouette.png
- results/B7_Chon_So_Cum.csv
- results/B7_Bang_Cheo_Cum_Outcome.csv
- results/B7_Baseline_10_Fold.csv
- results/B7_So_Sanh_Baseline.png
- results/B7_Ket_Qua_Gom_Cum_Baseline.xlsx
Quan sát số cụm được chọn và căn cứ chọn, ARI, bảng chéo cụm–Outcome, bảng so sánh Baseline và kết luận hai câu hỏi nghiên cứu.
5. Chạy kiểm thử B4
Tại Terminal ở thư mục gốc dự án, chạy:
python -m pytest tests/test_naive_bayes.py -v
Nếu kiểm thử thành công, Terminal hiển thị PASSED. Nếu lỗi không tìm thấy module, kiểm tra thư mục hiện hành, file models/naive_bayes.py, file tests/test_naive_bayes.py và Python Interpreter đang dùng.
6. Huấn luyện và chạy ứng dụng dự đoán
Phần này mô tả quy trình triển khai Streamlit. Tên file mô hình và khóa trong gói lưu phải khớp với mã app.py thực tế.
6.1. Huấn luyện mô hình cuối cùng
Ứng dụng minh họa sử dụng Gaussian Naive Bayes với 8 thuộc tính gốc. PCA được nghiên cứu và so sánh ở B5–B6, nhưng không nhất thiết là đầu vào của ứng dụng.

Quy trình: đọc data/diabetes.csv; tách X và y; chuyển 0 nghi thiếu thành NaN ở 5 cột; fit Imputer Median; fit StandardScaler; huấn luyện Gaussian Naive Bayes; lưu mô hình cùng các bước tiền xử lý.
6.2. Lưu mô hình bằng Joblib
Ví dụ cấu trúc gói lưu:
import joblib

package = {
    "model": model,
    "imputer": imputer,
    "scaler": scaler,
    "feature_names": feature_names
}

joblib.dump(package, "diabetes_model.joblib")
Đây là ví dụ minh họa. Tên file và tên khóa phải thống nhất với chương trình app.py.
6.3. Giao diện Streamlit
Giao diện nhận 8 thuộc tính: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age.

Khi nhấn nút dự đoán, ứng dụng thu thập 8 giá trị, tạo dữ liệu đúng tên và thứ tự cột, dùng Imputer và Scaler đã lưu, đưa dữ liệu vào Gaussian Naive Bayes rồi hiển thị Outcome và xác suất nếu mô hình hỗ trợ predict_proba().

Không tính lại Median hoặc StandardScaler từ riêng dữ liệu người dùng nhập. Phải dùng đúng các đối tượng tiền xử lý đã học khi huấn luyện.
6.4. Chạy bằng Terminal
Tại thư mục gốc dự án:
python -m streamlit run app.py
Mở địa chỉ Streamlit hiển thị trong Terminal nếu trình duyệt chưa tự mở.
6.5. Chạy bằng file BAT trên Windows
Nếu dự án có run_app.bat, nhấp đúp file để khởi chạy. Nội dung tham khảo:
@echo off
cd /d "%~dp0"

python -m streamlit run app.py

pause
File BAT đặt cùng cấp với app.py; máy cần cài Python, Streamlit và các thư viện cần thiết.
6.6. Kiểm tra ứng dụng
1. Mở ứng dụng trên trình duyệt.
2. Nhập đủ 8 thuộc tính.
3. Nhấn nút dự đoán.
4. Kiểm tra kết quả hiển thị.
5. Thử một bộ giá trị khác.
Kết quả chỉ là dự đoán của mô hình học từ Pima Indians Diabetes, không phải chẩn đoán y khoa.
7. Thứ tự chạy toàn bộ dự án
1. B1 – Tìm hiểu bộ dữ liệu.
2. B2 – Phân tích khám phá dữ liệu.
3. B3 – Tiền xử lý và kiểm tra rò rỉ.
4. B4 – Gaussian Naive Bayes tự viết và đối chiếu Scikit-learn.
5. Chạy kiểm thử B4 bằng Pytest.
6. B5 – Tự xây dựng PCA bằng NumPy.
7. B6 – Thí nghiệm Naive Bayes trên PCA.
8. B7 – K-means, Baseline và câu hỏi nghiên cứu.
9. Huấn luyện mô hình cuối cùng cho ứng dụng.
10. Chạy app.py bằng Streamlit và kiểm tra dự đoán.
B5, B6 và B7 nên được chạy theo thứ tự vì B6 sử dụng PCA và B7 đọc một số kết quả được xuất từ B5, B6.
8. Lỗi thường gặp và cách xử lý
Lỗi	Nguyên nhân thường gặp	Cách xử lý
Không tìm thấy data/diabetes.csv	Sai vị trí hoặc tên file	Đặt file đúng trong data
Không tìm thấy module models	Chạy notebook sai thư mục hoặc thiếu file	Mở VS Code tại thư mục gốc, kiểm tra models
ModuleNotFoundError	Chưa cài thư viện hoặc sai Interpreter	Cài thư viện trong đúng môi trường Python
PermissionError khi xuất Excel	File Excel đang mở	Đóng Excel rồi chạy lại cell xuất
Pytest báo lỗi	Thiếu file kiểm thử hoặc sai thư mục	Kiểm tra tests/test_naive_bayes.py, chạy từ thư mục gốc
Streamlit không tìm thấy mô hình	Sai đường dẫn hoặc chưa lưu mô hình	Kiểm tra tên file và đường dẫn trong app.py
Ứng dụng thiếu thư viện	Chưa cài Streamlit/Joblib	Cài thư viện trong đúng môi trường Python
9. Lưu ý khi đọc kết quả
1. Không tự tạo số liệu Accuracy, F1, AUC hoặc ARI nếu chưa chạy notebook.
2. Không kết luận PCA làm mô hình tốt hơn chỉ vì PCA đã khử tương quan.
3. Không đưa Outcome vào đầu vào K-means.
4. Trong Training/Testing và Cross Validation, các bước học tham số tiền xử lý chỉ fit trên Training của lần chia tương ứng.
5. Phân biệt phân loại có giám sát với gom cụm không giám sát.
6. Ứng dụng phải dùng đúng thứ tự thuộc tính và bước tiền xử lý khi huấn luyện.
7. Đóng file Excel trước khi chạy lại notebook có thao tác ghi đè.
10. Kết luận
Dự án MachineLearning_Diabetes thực hiện quy trình học máy gồm tìm hiểu dữ liệu, khám phá dữ liệu, tiền xử lý, xây dựng Gaussian Naive Bayes, tự cài đặt PCA, đánh giá Naive Bayes trên các số chiều khác nhau, gom cụm K-means và so sánh các mô hình Baseline.

Sau các bước thực nghiệm, Gaussian Naive Bayes được sử dụng để xây dựng ứng dụng Streamlit minh họa việc nhập thông tin và dự đoán. Dự án thể hiện quy trình từ xử lý dữ liệu, xây dựng và đánh giá mô hình đến triển khai ứng dụng Machine Learning đơn giản.

Nguồn dữ liệu tham khảo: Pima Indians Diabetes Database
https://www.kaggle.com/code/mragpavank/pima-indians-diabetes-database

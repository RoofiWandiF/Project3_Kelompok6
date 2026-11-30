# IrisLab — Website Klasifikasi Bunga Iris

Website pembelajaran Machine Learning dengan HTML, CSS, JavaScript, Python Flask, dan scikit-learn. Website menyediakan penjelajah dataset, simulasi prediksi KNN dan Random Forest, evaluasi model, confusion matrix, serta feature importance.

## 1. Persiapan

Disarankan Python 3.10 atau lebih baru.

```bash
python -m venv venv
```

Aktifkan environment:

**Windows PowerShell**
```powershell
.\venv\Scripts\Activate.ps1
```

**Windows CMD**
```cmd
venv\Scripts\activate
```

Install library:

```bash
pip install -r requirements.txt
```

## 2. Jalankan website

```bash
python app.py
```

Buka `http://127.0.0.1:5000` pada browser.

## 3. Struktur folder

```text
iris_classification_website/
├── app.py
├── model.py
├── eda.py
├── cek_dataset.py
├── requirements.txt
├── README.md
├── dataset/
│   ├── iris.data
│   └── iris.names
├── templates/
│   └── index.html
└── static/
    ├── css/style.css
    └── js/main.js
```

## 4. Alur Machine Learning (disesuaikan dengan notebook Project 3 Iris)

- Dataset: file `dataset/iris.data` dari UCI Iris, 150 observasi, empat fitur numerik, dan tiga kelas.
- Split: 80% data latih dan 20% data uji, stratified, `random_state=42`.
- Validasi: Stratified 5-Fold untuk tuning; Repeated Stratified 5-Fold (5 fold × 3 ulangan) untuk ringkasan kestabilan skor.
- KNN: pipeline `StandardScaler` + `KNeighborsClassifier`; `GridSearchCV` menguji K = 1, 3, 5, 7, 9, 11, 13, 15 dan bobot `uniform`/`distance`, dengan accuracy sebagai scoring.
- Random Forest: `GridSearchCV` menguji `n_estimators` = 100, 200, 300; `max_depth` = None, 3, 5, 10; dan `min_samples_leaf` = 1, 2, 4, dengan accuracy sebagai scoring.
- Evaluasi: accuracy, precision, recall, F1-score, confusion matrix, validasi silang berulang, dan feature importance.
- Simulator prediksi: nilai K awal mengikuti K terbaik hasil tuning; pengguna tetap dapat mengubah K dan jumlah pohon untuk percobaan interaktif.

## 5. Catatan akademik

Model website membaca file `dataset/iris.data` secara lokal. Label kelas pada file UCI (`Iris-setosa`, `Iris-versicolor`, `Iris-virginica`) dipertahankan pada proses pelatihan dan ditampilkan dengan format yang lebih mudah dibaca.

Hasil evaluasi dapat berubah jika dataset, pembagian data, versi library, atau parameter diubah. Feature importance menunjukkan kontribusi relatif menurut model Random Forest, bukan hubungan sebab-akibat.

Gambar hero menggunakan URL Unsplash dan Google Fonts/Chart.js menggunakan CDN, sehingga elemen eksternal tersebut memerlukan koneksi internet. Prediksi dan pelatihan model berjalan lokal setelah dependency Python terpasang.


## Deploy ke Vercel

- Entrypoint: `app.py` (variabel `app`), file statis di `public/static/`.
- Hasil training disimpan di `model_cache.joblib` agar server cepat menyala.
  Jika `model.py` atau `dataset/iris.data` diubah, buat ulang dengan `python build_cache.py`
  lalu commit file cache yang baru.
- Library untuk website: `requirements.txt`. Untuk EDA/notebook lokal: `pip install -r requirements-dev.txt`.

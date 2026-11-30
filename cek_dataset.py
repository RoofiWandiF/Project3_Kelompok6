import pandas as pd
import os

# Lokasi dataset
file_path = os.path.join("dataset", "iris.data")

# Nama kolom dataset
columns = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species"
]

# Membaca dataset
df = pd.read_csv(file_path, header=None, names=columns)

# Menghapus baris kosong jika ada
df = df.dropna(how="all")

# Menampilkan 5 data pertama
print("===== 5 DATA PERTAMA =====")
print(df.head())

# Menampilkan ukuran dataset
print("\n===== UKURAN DATASET =====")
print("Jumlah baris dan kolom:", df.shape)

# Menampilkan informasi dataset
print("\n===== INFORMASI DATASET =====")
print(df.info())

# Menghitung jumlah setiap kelas bunga
print("\n===== JUMLAH SETIAP KELAS =====")
print(df["species"].value_counts())

# Memeriksa data kosong
print("\n===== DATA KOSONG =====")
print(df.isnull().sum())

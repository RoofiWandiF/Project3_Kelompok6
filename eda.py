# ============================================
# PROJECT 3 - IRIS FLOWER CLASSIFICATION
# TAHAP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ============================================
# 1. MEMBACA DATASET
# ============================================

file_path = os.path.join("dataset", "iris.data")

columns = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species"
]

df = pd.read_csv(file_path, header=None, names=columns)
df = df.dropna(how="all")

# Membuat folder penyimpanan grafik
os.makedirs("output/eda", exist_ok=True)

# Pengaturan tampilan grafik
sns.set_theme(style="whitegrid")

print("=" * 50)
print("EXPLORATORY DATA ANALYSIS - IRIS DATASET")
print("=" * 50)


# ============================================
# 2. INFORMASI DATASET
# ============================================

print("\n1. INFORMASI DATASET")
print(df.info())

print("\n2. LIMA DATA PERTAMA")
print(df.head())

print("\n3. STATISTIK DESKRIPTIF")
print(df.describe())

print("\n4. JUMLAH DATA SETIAP KELAS")
print(df["species"].value_counts())

print("\n5. PEMERIKSAAN DATA KOSONG")
print(df.isnull().sum())

print("\n6. PEMERIKSAAN DATA DUPLIKAT")
print("Jumlah data duplikat:", df.duplicated().sum())


# ============================================
# 3. VISUALISASI DISTRIBUSI KELAS
# ============================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="species",
    hue="species",
    palette="Set2",
    legend=False
)

plt.title("Distribusi Jumlah Setiap Jenis Bunga")
plt.xlabel("Jenis Bunga")
plt.ylabel("Jumlah Data")
plt.tight_layout()

plt.savefig("output/eda/01_distribusi_kelas.png")
plt.show()


# ============================================
# 4. HISTOGRAM SETIAP FITUR
# ============================================

features = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]

df[features].hist(
    figsize=(12, 9),
    bins=15,
    edgecolor="black"
)

plt.suptitle(
    "Distribusi Nilai Setiap Fitur Iris",
    fontsize=16
)

plt.tight_layout()
plt.savefig("output/eda/02_histogram.png")
plt.show()


# ============================================
# 5. BOXPLOT BERDASARKAN JENIS BUNGA
# ============================================

plt.figure(figsize=(14, 9))

for i, feature in enumerate(features, 1):

    plt.subplot(2, 2, i)

    sns.boxplot(
        data=df,
        x="species",
        y=feature,
        hue="species",
        palette="Set2",
        legend=False
    )

    plt.title(f"Boxplot {feature}")
    plt.xlabel("Jenis Bunga")
    plt.ylabel(feature)

plt.suptitle(
    "Perbandingan Sebaran Fitur Berdasarkan Jenis Bunga",
    fontsize=16
)

plt.tight_layout()
plt.savefig("output/eda/03_boxplot.png")
plt.show()


# ============================================
# 6. SCATTER PLOT
# ============================================

plt.figure(figsize=(8, 6))

sns.scatterplot(
    data=df,
    x="petal_length",
    y="petal_width",
    hue="species",
    s=80,
    palette="Set2"
)

plt.title("Hubungan Petal Length dan Petal Width")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.legend(title="Jenis Bunga")

plt.tight_layout()
plt.savefig("output/eda/04_scatterplot.png")
plt.show()


# ============================================
# 7. CORRELATION HEATMAP
# ============================================

correlation = df[features].corr()

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap Fitur Iris")

plt.tight_layout()
plt.savefig("output/eda/05_correlation_heatmap.png")
plt.show()


# ============================================
# 8. KESIMPULAN AWAL
# ============================================

print("\n" + "=" * 50)
print("EDA SELESAI")
print("=" * 50)

print("\nSeluruh grafik berhasil disimpan di:")
print("output/eda/")

print("\nJumlah sampel:", len(df))
print("Jumlah fitur:", len(features))
print("Jumlah kelas:", df["species"].nunique())

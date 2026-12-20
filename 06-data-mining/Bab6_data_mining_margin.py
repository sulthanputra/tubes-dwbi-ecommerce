    # ============================================================
# BAB 6 - IMPLEMENTASI DATA MINING
# Prediksi Transaksi Margin Rendah (Low Profit Margin) - Decision Tree
# KPI terkait: Profit Margin dan Gross Profit (Perspektif Keuangan)
# ============================================================

# 6.5.1 Import Library
import gc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, roc_auc_score, precision_score, recall_score, f1_score
)
pd.set_option("display.width", 120)

# 6.5.2 Load Dataset (berkas CSV sumber yang sama dengan input ETL ke dw_ecommerce)
base = Path.home() / "Downloads" / "archive"  # <-- ubah jika folder CSV berbeda

orders = pd.read_csv(base / "ecommerce_sales_customer_analytics_150k.csv")
items = pd.read_csv(base / "order_items.csv")
customers = pd.read_csv(base / "customer_master.csv")
products = pd.read_csv(base / "product_catalog.csv")
print("Pesanan:", orders.shape, "| Item:", items.shape,
      "| Pelanggan:", customers.shape, "| Produk:", products.shape)

# 6.5.3 Integrasi Data dan Pembentukan Variabel Target
# Kategori produk dominan per pesanan (item dengan net_sales terbesar) dan jumlah item
items = items.merge(products[["product_id", "product_category"]],
                    on="product_id", how="left")
kategori_utama = (items.sort_values("net_sales", ascending=False)
                  .drop_duplicates("order_id")[["order_id", "product_category"]])
jumlah_item = items.groupby("order_id").size().rename("jumlah_item").reset_index()

df = (orders
      .merge(kategori_utama, on="order_id", how="left")
      .merge(jumlah_item, on="order_id", how="left")
      .merge(customers[["customer_id", "customer_acquisition_cost"]],
             on="customer_id", how="left"))

df["order_date"] = pd.to_datetime(df["order_date"])
df["year"] = df["order_date"].dt.year
df["month"] = df["order_date"].dt.month
df["is_weekend"] = (df["order_date"].dt.dayofweek >= 5).astype(int)
df["discount_pct"] = df["discount_amount"] / df["gross_sales"]
df["has_coupon"] = df["coupon_code"].notna().astype(int)
df["has_campaign"] = df["campaign_name"].notna().astype(int)

# KPI Profit Margin (%) = profit / net_sales x 100 (nilai dari berkas pesanan/header)
df["profit_margin"] = df["profit"] / df["net_sales"] * 100

# Target: 1 = margin rendah (di bawah kuartil pertama), 0 = margin normal
batas_margin = df["profit_margin"].quantile(0.25)
df["low_margin"] = (df["profit_margin"] < batas_margin).astype(int)

# Hemat memori: buang kolom yang tidak dipakai dan bebaskan tabel sumber
kolom_pakai = ["order_id", "profit", "profit_margin", "low_margin", "discount_pct",
               "gender", "customer_segment", "customer_country", "region",
               "payment_method", "sales_channel", "marketing_channel",
               "shipping_method", "warehouse", "product_category", "customer_age",
               "customer_acquisition_cost", "is_weekend", "has_coupon",
               "has_campaign", "year", "month", "jumlah_item", "quantity",
               "gross_sales", "discount_amount", "shipping_cost"]
df = df[kolom_pakai].copy()
del orders, items, customers, products, kategori_utama, jumlah_item
gc.collect()

print("Batas margin rendah (kuartil 1): %.2f%%" % batas_margin)
print("Jumlah pesanan:", df.shape[0])
print(df["low_margin"].value_counts())
print(df["low_margin"].value_counts(normalize=True).round(4))
print("Pesanan margin negatif:", (df["profit"] < 0).sum())

# 6.5.4 Pemeriksaan Struktur dan Tipe Data
print(df.dtypes)
print(df.isnull().sum()[df.isnull().sum() > 0])

# 6.5.5 Penentuan Fitur dan Target
# profit, net_sales, dan profit_margin TIDAK dipakai: merupakan hasil yang diprediksi.
# product_cost sengaja tidak dipakai agar model fokus pada faktor yang dapat
# dikendalikan (diskon, kanal). Atribut pengiriman, retur, ulasan, dan loyalitas
# tidak dipakai karena baru diketahui setelah transaksi (mencegah data leakage).
kolom_kategorikal = ["gender", "customer_segment", "customer_country", "region",
                     "payment_method", "sales_channel", "marketing_channel",
                     "shipping_method", "warehouse", "product_category"]
kolom_numerik = ["customer_age", "customer_acquisition_cost", "is_weekend",
                 "has_coupon", "has_campaign", "year", "month", "jumlah_item",
                 "quantity", "gross_sales", "discount_amount", "discount_pct",
                 "shipping_cost"]

X = df[kolom_kategorikal + kolom_numerik].copy()
X[kolom_numerik] = X[kolom_numerik].astype("float32")
y = df["low_margin"]

# 6.5.6 Pembagian Data Training dan Testing (80:20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Data training:", X_train.shape, "| Data testing:", X_test.shape)

# 6.5.7 Preprocessing: One-Hot Encoding + StandardScaler (fit hanya di data training)
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", dtype=np.float32),
     kolom_kategorikal),
    ("num", StandardScaler(), kolom_numerik),
])

# 6.5.8 Pembentukan Model Decision Tree
model = Pipeline([
    ("prep", preprocessor),
    ("clf", DecisionTreeClassifier(
        criterion="gini", max_depth=5, min_samples_leaf=50,
        random_state=42)),
])
model.fit(X_train, y_train)

# 6.5.9 Prediksi Kelas dan Probabilitas Margin Rendah
# (kelas 1 = margin rendah jika probabilitas > 0,5)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 6.5.10 Evaluasi: Accuracy dan baseline (selalu menebak "margin normal")
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Baseline (selalu margin normal):", round((y_test == 0).mean(), 4))

# 6.5.11 Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("TN, FP, FN, TP:", cm.ravel())
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Margin Normal", "Margin Rendah"],
            yticklabels=["Margin Normal", "Margin Rendah"])
plt.xlabel("Prediksi"); plt.ylabel("Aktual")
plt.title("Confusion Matrix - Prediksi Margin Rendah")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150); plt.show()

# 6.5.12 Classification Report
print(classification_report(y_test, y_pred,
                            target_names=["Margin Normal", "Margin Rendah"]))

# 6.5.13 ROC Curve dan AUC
fpr, tpr, _ = roc_curve(y_test, y_prob)
auc_score = roc_auc_score(y_test, y_prob)
print("AUC Score:", round(auc_score, 4))
plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc_score:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Acak")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Prediksi Margin Rendah"); plt.legend()
plt.tight_layout(); plt.savefig("roc_curve.png", dpi=150); plt.show()

# 6.5.14 Feature Importance
nama_fitur = model.named_steps["prep"].get_feature_names_out()
nama_fitur = [n.replace("cat__", "").replace("num__", "") for n in nama_fitur]
imp = (pd.Series(model.named_steps["clf"].feature_importances_, index=nama_fitur)
       .sort_values(ascending=False).head(10))
print(imp.round(4))
plt.figure(figsize=(8, 5))
sns.barplot(x=imp.values, y=imp.index, color="steelblue")
plt.xlabel("Importance"); plt.ylabel("Fitur"); plt.title("10 Fitur Terpenting")
plt.tight_layout(); plt.savefig("feature_importance.png", dpi=150); plt.show()

# Pemeriksaan fitur negara: proporsi margin rendah dan rata-rata diskon
# per negara pada data testing
cek_negara = X_test[["customer_country", "discount_pct"]].copy()
cek_negara["aktual"] = y_test.values
print(cek_negara.groupby("customer_country")
      .agg(jumlah_pesanan=("aktual", "count"),
           persen_margin_rendah=("aktual", "mean"),
           rata_diskon=("discount_pct", "mean"))
      .sort_values("jumlah_pesanan", ascending=False).round(4))


# Aturan Pohon Keputusan dalam satuan asli
# Fitur numerik sudah di-StandardScaler, jadi ambang batas pada pohon dikembalikan
# ke satuan aslinya (nilai x scale + mean) agar bisa dibaca, misalnya
# batas discount_pct.
def tampilkan_aturan(pipeline, kedalaman=3):
    prep = pipeline.named_steps["prep"]
    pohon = pipeline.named_steps["clf"].tree_
    nama = [n.replace("cat__", "").replace("num__", "")
            for n in prep.get_feature_names_out()]
    scaler = prep.named_transformers_["num"]
    jumlah_kat = len(nama) - len(kolom_numerik)   # kolom one-hot ada di depan

    def ke_satuan_asli(fitur, ambang):
        if fitur >= jumlah_kat:
            j = fitur - jumlah_kat
            return ambang * scaler.scale_[j] + scaler.mean_[j]
        return ambang

    def telusuri(node, level, indent):
        kiri, kanan = pohon.children_left[node], pohon.children_right[node]
        if kiri == -1 or level == kedalaman:
            nilai = pohon.value[node][0]
            prob = nilai[1] / nilai.sum()
            print(f"{indent}=> prob. margin rendah = {prob:.2f} "
                  f"(n = {pohon.n_node_samples[node]})")
            return
        f = pohon.feature[node]
        t = ke_satuan_asli(f, pohon.threshold[node])
        print(f"{indent}{nama[f]} <= {t:.4f}")
        telusuri(kiri, level + 1, indent + "|   ")
        print(f"{indent}{nama[f]} > {t:.4f}")
        telusuri(kanan, level + 1, indent + "|   ")

    telusuri(0, 0, "")

tampilkan_aturan(model, kedalaman=3)

# 6.5.15 Profil Margin berdasarkan Rentang Diskon dan Kategori Produk
batas_diskon = [-0.001, 0.05, 0.10, 0.20, 0.30, 1.0]
label_diskon = ["0-5%", "5-10%", "10-20%", "20-30%", ">30%"]
df["rentang_diskon"] = pd.cut(df["discount_pct"], batas_diskon, labels=label_diskon)
print(df.groupby("rentang_diskon", observed=True)
        .agg(jumlah_pesanan=("order_id", "count"),
             rata_margin=("profit_margin", "mean"),
             persen_margin_rendah=("low_margin", "mean")).round(3))
print(df.groupby("product_category")["profit_margin"].mean().sort_values().round(2))

# Perbandingan proporsi aktual dan probabilitas prediksi per rentang diskon
# pada data testing
uji = X_test[["discount_pct"]].copy()
uji["aktual"] = y_test.values
uji["probabilitas"] = y_prob
uji["rentang_diskon"] = pd.cut(uji["discount_pct"], batas_diskon, labels=label_diskon)
print(uji.groupby("rentang_diskon", observed=True)
         .agg(jumlah_pesanan=("aktual", "count"),
              persen_margin_rendah=("aktual", "mean"),
              rata_probabilitas=("probabilitas", "mean")).round(4))

# 6.5.16 Skor dan Kategori Risiko (batas probabilitas tetap)
# Rendah: <= 0,3 | Sedang: 0,3-0,5 | Tinggi: > 0,5 (= diprediksi margin rendah)
hasil = X_test.copy()
hasil["order_id"] = df.loc[X_test.index, "order_id"].values
hasil["aktual_margin_rendah"] = y_test.values
hasil["prediksi_margin_rendah"] = y_pred
hasil["probabilitas_margin_rendah"] = y_prob.round(4)
hasil["kategori_risiko"] = pd.cut(hasil["probabilitas_margin_rendah"],
                                  [0, 0.3, 0.5, 1.0], include_lowest=True,
                                  labels=["Rendah", "Sedang", "Tinggi"])
hasil.to_csv("hasil_prediksi_margin.csv", index=False)
print(hasil.groupby("kategori_risiko", observed=True)
           .agg(jumlah_pesanan=("order_id", "count"),
                margin_rendah_aktual=("aktual_margin_rendah", "sum"),
                persen_margin_rendah=("aktual_margin_rendah", "mean"),
                rata_diskon=("discount_pct", "mean")).round(4))

# 6.5.17 Simulasi Threshold Prediksi
baris = []
for t in [0.5, 0.4, 0.3, 0.2]:
    pred_t = (y_prob >= t).astype(int)
    baris.append({"threshold": t,
                  "pesanan_ditandai": int(pred_t.sum()),
                  "precision": precision_score(y_test, pred_t),
                  "recall": recall_score(y_test, pred_t),
                  "f1": f1_score(y_test, pred_t),
                  "accuracy": accuracy_score(y_test, pred_t)})
print(pd.DataFrame(baris).round(4))

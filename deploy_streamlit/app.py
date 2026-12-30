import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Retur Pesanan", layout="wide")

folder = Path(__file__).parent


@st.cache_resource
def load_model():
    return joblib.load(folder / "model_retur.pkl")


model = load_model()

with open(folder / "info_fitur.json") as f:
    info = json.load(f)

label = {
    "customer_segment": "Segmen pelanggan",
    "account_age_months": "Umur akun (bulan)",
    "customer_rating": "Rating dari pelanggan (1-5)",
    "survey_satisfaction_score": "Skor survei kepuasan (1-10)",
    "support_contact_count": "Jumlah kontak ke CS",
    "preferred_contact_channel": "Saluran kontak favorit",
    "estimated_monthly_spend_usd": "Perkiraan belanja bulanan (USD)",
    "product_category": "Kategori produk",
    "product_weight_kg": "Berat produk (kg)",
    "package_size": "Ukuran paket",
    "order_value_band": "Rentang nilai pesanan (USD)",
    "order_priority": "Prioritas pesanan",
    "payment_method": "Metode pembayaran",
    "order_amount_hike_pct": "Kenaikan nilai pesanan (%)",
    "shipping_method": "Metode pengiriman",
    "delivery_status": "Status pengiriman",
    "promised_delivery_days": "Janji lama pengiriman (hari)",
    "warehouse_processing_hours": "Lama proses di gudang (jam)",
    "delivery_attempts": "Jumlah percobaan pengiriman",
    "locker_distance_km": "Jarak ke loker (km)",
}


def pilih(kolom):
    return st.selectbox(label[kolom], info["kategori"][kolom], index=None,
                        placeholder="Pilih", key=kolom)


# besar langkah tombol + / - untuk kolom desimal
langkah = {
    "product_weight_kg": 0.5,
    "survey_satisfaction_score": 0.5,
    "estimated_monthly_spend_usd": 10.0,
    "order_amount_hike_pct": 0.5,
    "warehouse_processing_hours": 1.0,
    "locker_distance_km": 0.5,
}


def isi_angka(kolom, bulat=False):
    bawah, _, atas = info["angka"][kolom]
    if bulat:
        return st.number_input(label[kolom], int(bawah), int(atas), int(bawah), step=1, key=kolom)
    return st.number_input(label[kolom], float(bawah), float(atas), float(bawah),
                           step=langkah[kolom], key=kolom)


# sidebar
st.sidebar.header("Tentang Model")
st.sidebar.write("Model yang dipakai adalah Random Forest hasil tuning, "
                 "dengan preprocessing dan SMOTE di dalam pipeline.")
st.sidebar.write("Hasil pada data uji:")
st.sidebar.table(pd.DataFrame({"Nilai": [0.851, 0.706, 0.691, 0.698]},
                              index=["Accuracy", "Precision", "Recall", "F1-Score"]))
with st.sidebar.expander("Penjelasan fitur"):
    for kolom in label:
        st.write(f"**{kolom}** : {label[kolom]}")

st.title("Prediksi Pengajuan Retur Pesanan")
st.write("Atur angka dengan tombol **−** / **+** dan pilih kategori dari daftar, lalu klik **Prediksi**.")

with st.form("form_input"):
    tab1, tab2, tab3 = st.tabs(["Pelanggan", "Pesanan & Produk", "Pengiriman"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            customer_segment = pilih("customer_segment")
            account_age_months = isi_angka("account_age_months", bulat=True)
            customer_rating = isi_angka("customer_rating", bulat=True)
            survey_satisfaction_score = isi_angka("survey_satisfaction_score")
        with c2:
            support_contact_count = isi_angka("support_contact_count", bulat=True)
            preferred_contact_channel = pilih("preferred_contact_channel")
            estimated_monthly_spend_usd = isi_angka("estimated_monthly_spend_usd")

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            product_category = pilih("product_category")
            product_weight_kg = isi_angka("product_weight_kg")
            package_size = pilih("package_size")
            order_value_band = pilih("order_value_band")
        with c2:
            order_priority = pilih("order_priority")
            payment_method = pilih("payment_method")
            order_amount_hike_pct = isi_angka("order_amount_hike_pct")

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            shipping_method = pilih("shipping_method")
            delivery_status = pilih("delivery_status")
            promised_delivery_days = isi_angka("promised_delivery_days", bulat=True)
        with c2:
            warehouse_processing_hours = isi_angka("warehouse_processing_hours")
            delivery_attempts = isi_angka("delivery_attempts", bulat=True)
            locker_distance_km = isi_angka("locker_distance_km")

    tombol = st.form_submit_button("Prediksi", type="primary")

if tombol:
    data = {
        "customer_segment": customer_segment,
        "account_age_months": account_age_months,
        "customer_rating": customer_rating,
        "survey_satisfaction_score": survey_satisfaction_score,
        "support_contact_count": support_contact_count,
        "preferred_contact_channel": preferred_contact_channel,
        "estimated_monthly_spend_usd": estimated_monthly_spend_usd,
        "product_category": product_category,
        "product_weight_kg": product_weight_kg,
        "package_size": package_size,
        "order_value_band": order_value_band,
        "order_priority": order_priority,
        "payment_method": payment_method,
        "order_amount_hike_pct": order_amount_hike_pct,
        "shipping_method": shipping_method,
        "delivery_status": delivery_status,
        "promised_delivery_days": promised_delivery_days,
        "warehouse_processing_hours": warehouse_processing_hours,
        "delivery_attempts": delivery_attempts,
        "locker_distance_km": locker_distance_km,
    }

    belum_diisi = [label[k] for k, v in data.items() if v is None]

    if belum_diisi:
        st.warning("Data berikut belum diisi: " + ", ".join(belum_diisi))
    else:
        df_input = pd.DataFrame([data])[info["kolom"]]
        peluang = model.predict_proba(df_input)[0][1]
        hasil = model.predict(df_input)[0]

        st.subheader("Hasil Prediksi")
        st.metric("Peluang Retur", f"{peluang * 100:.1f}%")
        st.progress(float(peluang))

        if hasil == 1:
            st.error("Pesanan ini **berisiko diretur**. Sebaiknya pelanggan dihubungi lebih awal.")
        else:
            st.success("Pesanan ini **kemungkinan tidak diretur**.")

# feature importance
st.divider()
st.subheader("Faktor yang Paling Memengaruhi Retur")

nama_fitur = model.named_steps["columntransformer"].get_feature_names_out()
nama_fitur = [n.split("__")[1] for n in nama_fitur]
importance = pd.Series(model.named_steps["randomforestclassifier"].feature_importances_,
                       index=nama_fitur).sort_values(ascending=False).head(10)

st.bar_chart(importance, horizontal=True, color="#1E88E5")
st.caption("Semakin sering pelanggan menghubungi CS dan semakin rendah skor kepuasannya, "
           "semakin besar peluang pesanan diretur.")

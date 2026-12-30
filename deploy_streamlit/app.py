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


# pilihan nilai untuk kolom angka
pilihan = dict(info["kategori"])
pilihan["account_age_months"] = list(range(0, 22))
pilihan["customer_rating"] = [1, 2, 3, 4, 5]
pilihan["support_contact_count"] = list(range(0, 11))
pilihan["promised_delivery_days"] = list(range(0, 16))
pilihan["delivery_attempts"] = [1, 2, 3]
pilihan["survey_satisfaction_score"] = [x / 2 for x in range(2, 21)]
pilihan["order_amount_hike_pct"] = [x / 2 for x in range(22, 61)]
pilihan["estimated_monthly_spend_usd"] = list(range(20, 741, 10))
pilihan["locker_distance_km"] = [x / 2 for x in range(1, 69)]
pilihan["product_weight_kg"] = [0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7.5, 10,
                                15, 20, 30, 50, 75, 100, 150, 200, 250, 290]
pilihan["warehouse_processing_hours"] = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 36, 48,
                                         72, 96, 120, 168, 240, 336, 500, 1000, 1500, 2000, 2500]


def pilih(kolom):
    return st.selectbox(label[kolom], pilihan[kolom], index=None,
                        placeholder="Pilih", key=kolom)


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

with st.form("form_input"):
    tab1, tab2, tab3 = st.tabs(["Pelanggan", "Pesanan & Produk", "Pengiriman"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            customer_segment = pilih("customer_segment")
            preferred_contact_channel = pilih("preferred_contact_channel")
            account_age_months = pilih("account_age_months")
            customer_rating = pilih("customer_rating")
        with c2:
            survey_satisfaction_score = pilih("survey_satisfaction_score")
            support_contact_count = pilih("support_contact_count")
            estimated_monthly_spend_usd = pilih("estimated_monthly_spend_usd")

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            product_category = pilih("product_category")
            package_size = pilih("package_size")
            order_value_band = pilih("order_value_band")
            order_priority = pilih("order_priority")
        with c2:
            payment_method = pilih("payment_method")
            product_weight_kg = pilih("product_weight_kg")
            order_amount_hike_pct = pilih("order_amount_hike_pct")

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            shipping_method = pilih("shipping_method")
            delivery_status = pilih("delivery_status")
            promised_delivery_days = pilih("promised_delivery_days")
        with c2:
            warehouse_processing_hours = pilih("warehouse_processing_hours")
            delivery_attempts = pilih("delivery_attempts")
            locker_distance_km = pilih("locker_distance_km")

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

    # cek kolom yang belum dipilih, dikelompokkan per tab
    kolom_tab = {
        "Pelanggan": list(data)[:7],
        "Pesanan & Produk": list(data)[7:14],
        "Pengiriman": list(data)[14:],
    }
    belum_diisi = []
    for nama_tab, daftar in kolom_tab.items():
        kosong = [label[k] for k in daftar if data[k] is None]
        if kosong:
            belum_diisi.append(f"**{nama_tab}**: " + ", ".join(kosong))

    if belum_diisi:
        st.info("Masih ada yang belum dipilih, cek tab berikut:\n\n" + "\n\n".join(belum_diisi))
    else:
        df_input = pd.DataFrame([data])[info["kolom"]]
        peluang = model.predict_proba(df_input)[0][1]
        hasil = model.predict(df_input)[0]

        st.subheader("Hasil Prediksi")
        if hasil == 1:
            st.markdown("#### Pesanan ini :orange[**berisiko diretur**]")
        else:
            st.markdown("#### Pesanan ini :blue[**kemungkinan tidak diretur**]")

        st.metric("Peluang Retur", f"{peluang * 100:.1f}%")
        st.progress(float(peluang))

# feature importance
st.divider()
st.subheader("Faktor yang Paling Memengaruhi Retur")

nama_fitur = model.named_steps["columntransformer"].get_feature_names_out()
nama_fitur = [n.split("__")[1] for n in nama_fitur]
importance = pd.Series(model.named_steps["randomforestclassifier"].feature_importances_,
                       index=nama_fitur).sort_values(ascending=False).head(10)

st.bar_chart(importance, horizontal=True, sort=False, color="#1E88E5")
st.caption("Semakin sering pelanggan menghubungi CS dan semakin rendah skor kepuasannya, "
           "semakin besar peluang pesanan diretur.")

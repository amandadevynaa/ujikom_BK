import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Prediksi Retur Pesanan', page_icon='📦', layout='wide')

KETERANGAN = {
    'customer_segment': 'Segmen pelanggan',
    'account_age_months': 'Umur akun (bulan)',
    'customer_rating': 'Rating dari pelanggan (1–5)',
    'survey_satisfaction_score': 'Skor survei kepuasan (1–10)',
    'support_contact_count': 'Jumlah kontak ke CS',
    'preferred_contact_channel': 'Saluran kontak favorit',
    'estimated_monthly_spend_usd': 'Perkiraan belanja bulanan (USD)',
    'product_category': 'Kategori produk',
    'product_weight_kg': 'Berat produk (kg)',
    'package_size': 'Ukuran paket',
    'order_value_band': 'Rentang nilai pesanan (USD)',
    'order_priority': 'Prioritas pesanan',
    'payment_method': 'Metode pembayaran',
    'order_amount_hike_pct': 'Kenaikan nilai pesanan (%)',
    'shipping_method': 'Metode pengiriman',
    'delivery_status': 'Status pengiriman',
    'promised_delivery_days': 'Janji lama pengiriman (hari)',
    'warehouse_processing_hours': 'Lama proses di gudang (jam)',
    'delivery_attempts': 'Jumlah percobaan pengiriman',
    'locker_distance_km': 'Jarak ke loker (km)',
}

KELOMPOK = {
    'Pelanggan': ['customer_segment', 'account_age_months', 'customer_rating',
                  'survey_satisfaction_score', 'support_contact_count',
                  'preferred_contact_channel', 'estimated_monthly_spend_usd'],
    'Pesanan & Produk': ['product_category', 'product_weight_kg', 'package_size',
                         'order_value_band', 'order_priority', 'payment_method',
                         'order_amount_hike_pct'],
    'Pengiriman': ['shipping_method', 'delivery_status', 'promised_delivery_days',
                   'warehouse_processing_hours', 'delivery_attempts', 'locker_distance_km'],
}

KOLOM_BULAT = {'account_age_months', 'customer_rating', 'support_contact_count',
               'promised_delivery_days', 'delivery_attempts'}


FOLDER = Path(__file__).parent


@st.cache_resource
def muat_model():
    return joblib.load(FOLDER / 'model_retur.pkl')


@st.cache_data
def muat_info():
    with open(FOLDER / 'info_fitur.json') as f:
        return json.load(f)


@st.cache_data
def hitung_importance(_model):
    nama = _model.named_steps['columntransformer'].get_feature_names_out()
    nama = [n.split('__')[1] for n in nama]
    nilai = _model.named_steps['randomforestclassifier'].feature_importances_
    return pd.Series(nilai, index=nama).sort_values(ascending=False).head(10)


def input_fitur(kolom, info):
    label = KETERANGAN[kolom]
    if kolom in info['kategori']:
        return st.selectbox(label, info['kategori'][kolom], key=kolom)
    minimum, median, maksimum = info['angka'][kolom]
    if kolom in KOLOM_BULAT:
        return st.number_input(label, int(minimum), int(maksimum), int(median), step=1, key=kolom)
    return st.number_input(label, float(minimum), float(maksimum), float(median), key=kolom)


model = muat_model()
info = muat_info()

with st.sidebar:
    st.header('Tentang Model')
    st.write('Model: **Random Forest** (hasil hyperparameter tuning) dengan preprocessing dan SMOTE di dalam pipeline.')
    st.write('Performa pada data uji:')
    st.table(pd.DataFrame({'Nilai': [0.851, 0.706, 0.691, 0.698]},
                          index=['Accuracy', 'Precision', 'Recall', 'F1-Score']))
    with st.expander('Penjelasan fitur'):
        for kolom, ket in KETERANGAN.items():
            st.markdown(f'- `{kolom}`: {ket}')

st.title('📦 Prediksi Pengajuan Retur Pesanan')
st.write('Isi data pesanan di bawah, lalu tekan **Prediksi** untuk melihat apakah pesanan '
         'berisiko diretur. Nilai awal setiap kolom adalah nilai tengah (median) dari data latih.')

with st.form('form_prediksi'):
    data = {}
    for tab, (nama_kelompok, daftar_kolom) in zip(st.tabs(list(KELOMPOK)), KELOMPOK.items()):
        with tab:
            kiri, kanan = st.columns(2)
            for i, kolom in enumerate(daftar_kolom):
                with kiri if i % 2 == 0 else kanan:
                    data[kolom] = input_fitur(kolom, info)
    tombol = st.form_submit_button('Prediksi', type='primary', use_container_width=True)

if tombol:
    masukan = pd.DataFrame([data])[info['kolom']]
    peluang = model.predict_proba(masukan)[0][1]
    prediksi = model.predict(masukan)[0]

    st.subheader('Hasil Prediksi')
    kol1, kol2 = st.columns([1, 2])
    kol1.metric('Peluang Retur', f'{peluang:.1%}')
    with kol2:
        if prediksi == 1:
            st.error('⚠️ Pesanan ini **berisiko diretur**. Pertimbangkan untuk menghubungi pelanggan lebih awal.')
        else:
            st.success('✅ Pesanan ini **kemungkinan tidak diretur**.')
        st.progress(float(peluang))

    with st.expander('Lihat data yang dimasukkan'):
        st.dataframe(masukan.T.rename(columns={0: 'Nilai'}).astype(str))

st.divider()
st.subheader('Faktor yang Paling Memengaruhi Retur')
st.write('10 fitur dengan pengaruh terbesar pada keputusan model (feature importance).')
st.bar_chart(hitung_importance(model), horizontal=True, color='#1E88E5')
st.caption('Makin sering pelanggan menghubungi CS dan makin rendah skor kepuasannya, makin besar peluang retur.')

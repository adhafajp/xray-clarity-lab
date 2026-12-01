"""Short in-app learning guide."""
import streamlit as st
import pandas as pd

def render_guide_tab(heading):
    heading(
        "Panduan Penggunaan & Kamus Istilah",
        "Penjelasan singkat dengan bahasa sehari-hari agar alur pengolahan citra mudah diikuti oleh siapa saja.",
        "PANDUAN",
    )

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            '<div class="note-strip"><b>Langkah 1 — Pilih atau Unggah Citra</b><br>'
            'Gunakan foto rontgen dada bawaan atau unggah berkas PNG/JPG Anda sendiri. '
            'Citra otomatis diubah ke format keabuan (grayscale 8-bit, rentang 0–255).</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="note-strip"><b>Langkah 2 — Amati Analisis & Simulasi</b><br>'
            'Pada tab <b>Analisis Otomatis</b>, sistem menilai apakah citra bersih atau berderau, '
            'memilih filter yang sesuai, lalu menampilkan peta fokus Grad-CAM.</div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="note-strip"><b>Langkah 3 — Eksplorasi Parameter Manual</b><br>'
            'Buka tab <b>Perbandingan Filter</b>, <b>Metrik &amp; Grafik</b>, dan <b>Histogram</b> '
            'untuk mengubah slider parameter di sidebar dan mengunduh hasil uji (PNG/CSV).</div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Kamus Istilah Ringkas")
    glossary = pd.DataFrame([
        ("Derau Gaussian (sigma)", "Gangguan berupa bintik halus merata seperti pasir. Makin besar nilai sigma, makin kabur/berpasir gambarnya."),
        ("Derau Salt-and-Pepper", "Gangguan berupa titik putih pekat (255) dan hitam pekat (0) yang muncul acak pada persentase piksel tertentu."),
        ("Random Seed (42)", "Kunci acak agar pola derau yang dihasilkan selalu sama persis setiap pengujian diulang sehingga perbandingan tetap adil."),
        ("Median Filter (ksize)", "Mengambil nilai tengah dalam kotak piksel (misal 5×5). Sangat efektif membuang titik hitam-putih Salt-and-Pepper."),
        ("Bilateral Filter (d, sigma)", "Menghaluskan area berderau berdasarkan kedekatan jarak dan kemiripan warna sekaligus, sehingga tepi tulang tetap tajam."),
        ("CLAHE (clipLimit, grid)", "Memperbaiki kontras secara lokal per petak gambar. Cocok untuk citra pudar/kontras rendah, namun bukan peredam derau utama."),
        ("PSNR (dB)", "Mengukur kebersihan sinyal citra hasil terhadap citra asli. Semakin tinggi nilainya (misal >30 dB), semakin baik."),
        ("SSIM (0 sampai 1)", "Mengukur kemiripan struktur, tepi, dan terang-gelap menurut mata manusia. Semakin mendekati 1,0 semakin mirip citra asli."),
        ("MSE", "Rata-rata kuadrat kesalahan nilai piksel terhadap citra asli. Semakin kecil (mendekati 0), semakin sedikit kesalahannya."),
        ("Grad-CAM & Kotak Fokus", "Peta warna yang menunjukkan bagian mana dari citra yang paling memengaruhi keputusan model klasifikasi MobileNetV2."),
    ], columns=["Istilah / Parameter", "Penjelasan Sederhana"])
    st.dataframe(glossary, width="stretch", hide_index=True)

    st.markdown("### Ringkasan Pemilihan Filter")
    cheat = pd.DataFrame([
        ("Bintik hitam-putih tajam (Salt-and-Pepper)", "Median Filter", "Nilai tengah otomatis menyingkirkan piksel ekstrem 0 dan 255."),
        ("Bintik pasir halus merata (Gaussian)", "Bilateral Filter", "Menghaluskan derau tanpa mengaburkan batas struktur tulang."),
        ("Gambar pudar / kontras rendah (tanpa derau berat)", "CLAHE", "Memperjelas detail gelap-terang secara adaptif di tiap petak lokal."),
    ], columns=["Kondisi Citra", "Filter yang Disarankan", "Alasan Singkat"])
    st.dataframe(cheat, width="stretch", hide_index=True)


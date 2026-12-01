"""Panduan penggunaan lengkap, cara kerja algoritma, parameter sidebar, rumus metrik, dan kamus istilah."""
import pandas as pd
import streamlit as st


def render_guide_tab(heading):
    heading(
        "Panduan Penggunaan, Algoritma, Parameter, & Kamus Istilah",
        "Penjelasan lengkap dengan bahasa sederhana mengenai cara kerja tiap filter, jenis derau, parameter sidebar kiri, rumus metrik, dan istilah pengolahan citra.",
        "PANDUAN",
    )

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            '<div class="note-strip"><b>Langkah 1 — Pilih atau Unggah Citra</b><br>'
            'Pilih foto rontgen bawaan atau unggah berkas PNG, JPG, maupun DICOM (.dcm) di sidebar kiri. '
            'Citra otomatis diseragamkan ke format keabuan (grayscale 8-bit, rentang 0–255).</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="note-strip"><b>Langkah 2 — Jalankan Analisis & Simulasi</b><br>'
            'Di tab <b>Analisis Otomatis</b>, klik <b>Mulai Analisis Citra</b> untuk melihat rekomendasi filter dan peta fokus Grad-CAM, '
            'lalu coba simulasi gangguan Salt-and-Pepper 15% untuk melihat pemulihan otomatisnya.</div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="note-strip"><b>Langkah 3 — Bandingkan Parameter & Ekspor</b><br>'
            'Ubah slider di sidebar kiri lalu amati dampaknya di tab <b>Perbandingan Filter</b> (geser Before–After), '
            '<b>Metrik &amp; Grafik</b>, <b>Histogram</b>, dan <b>Uji Banyak Citra</b>.</div>',
            unsafe_allow_html=True,
        )

    st.markdown("### 1. Mengenal Jenis Derau & Cara Kerja 3 Algoritma Filter")
    algo_table = pd.DataFrame([
        (
            "Derau Gaussian",
            "Gangguan berupa bintik pasir halus merata (distribusi normal) seperti grain foto di ruang gelap. Makin besar nilai sigma, makin kasar permukaan gambar.",
            "Menyimulasikan gangguan acak merata untuk menguji kemampuan filter menghaluskan citra tanpa mengaburkan tepi.",
            "numpy.random.default_rng.normal",
        ),
        (
            "Derau Salt-and-Pepper",
            "Gangguan impuls berupa titik putih pekat (nilai 255 = garam) dan hitam pekat (nilai 0 = merica) yang muncul acak pada persentase piksel tertentu.",
            "Menyimulasikan kerusakan piksel ekstrem yang sangat mengganggu tampilan visual dan mudah mengecoh model klasifikasi.",
            "numpy.random.default_rng.random",
        ),
        (
            "Median Filter",
            "Filter non-linier yang mengurutkan seluruh piksel di dalam kotak kecil (misal 5×5) lalu mengganti piksel tengah dengan nilai mediannya.",
            "Sangat ampuh membuang titik hitam-putih Salt-and-Pepper karena nilai ekstrem 0 dan 255 otomatis tergeser ke ujung urutan.",
            "cv2.medianBlur()",
        ),
        (
            "Bilateral Filter",
            "Filter penghalus penjaga tepi (edge-preserving) yang merata-ratakan piksel tetangga dengan dua syarat: lokasinya dekat (sigmaSpace) dan warnanya mirip (sigmaColor).",
            "Terbaik untuk meredam derau pasir halus Gaussian sambil tetap menjaga garis tepi tulang dan batas organ tetap tajam.",
            "cv2.bilateralFilter()",
        ),
        (
            "CLAHE",
            "Contrast Limited Adaptive Histogram Equalization: membagi citra menjadi petak-petak kecil (tile grid), lalu meratakan kontras tiap petak dengan batas rem (clip limit).",
            "Memperjelas kontras lokal pada citra yang pudar/gelap. Bukan peredam derau utama; jika citra masih berderau, bintiknya bisa ikut menonjol.",
            "cv2.createCLAHE()",
        ),
    ], columns=["Derau / Algoritma", "Pengertian & Cara Kerja Sederhana", "Fungsi Utama", "Fungsi Pustaka"])
    st.dataframe(algo_table, width="stretch", hide_index=True)

    st.markdown("### 2. Petunjuk Lengkap Parameter di Sidebar Kiri")
    st.caption("Gunakan tabel ini sebagai contekan saat menggeser slider di panel sebelah kiri agar langsung paham apa yang berubah pada gambar.")

    param_table = pd.DataFrame([
        (
            "Median Filter",
            "Ukuran kernel (3–11, ganjil)",
            "5",
            "Ukuran kotak tetangga piksel (misal 5×5) yang diurutkan untuk diambil nilai tengahnya.",
            "Terlalu kecil (3): bintik tebal bisa tersisa. Terlalu besar (9–11): bintik hilang total, tapi garis tulang halus ikut kabur.",
        ),
        (
            "Bilateral Filter",
            "Diameter (d: 5–15)",
            "9",
            "Lebar area tetangga piksel yang ikut dihitung di sekitar setiap piksel.",
            "Makin besar diameter, area penghalusan makin luas tetapi waktu proses jadi lebih lama.",
        ),
        (
            "Bilateral Filter",
            "Sigma color (10–150)",
            "75",
            "Batas toleransi perbedaan warna/terang-gelap antar piksel tetangga yang boleh dicampur.",
            "Kecil (10–30): tepi sangat tajam tapi pasir halus kurang bersih. Besar (>120): gambar makin halus tapi batas tulang mulai memudar.",
        ),
        (
            "Bilateral Filter",
            "Sigma space (10–150)",
            "75",
            "Seberapa jauh pengaruh piksel tetangga berdasarkan jarak posisinya.",
            "Kecil: hanya piksel sangat dekat yang memengaruhi. Besar: piksel yang agak jauh ikut dirata-ratakan (selama warnanya mirip).",
        ),
        (
            "CLAHE",
            "Clip limit (1,0–8,0)",
            "2,0",
            "Batas 'rem' seberapa kuat kontras lokal boleh dinaikkan di setiap petak gambar.",
            "Rendah (1,0–2,0): kontras naik lembut dan aman. Tinggi (>4,0): kontras sangat tajam, tapi bintik derau ikut menonjol kasar.",
        ),
        (
            "CLAHE",
            "Tile grid (4–16)",
            "8 (8×8)",
            "Jumlah petak (kotak kecil) pembagi gambar saat perataan kontras lokal dilakukan.",
            "Kecil (4×4): penyesuaian kontras terasa lebih merata/global. Besar (16×16): sangat lokal pada detail kecil, tapi berisiko menonjolkan derau.",
        ),
        (
            "Derau Gaussian",
            "Intensitas · Sigma (5–60)",
            "20",
            "Tingkat keparahan bintik pasir halus merata yang disuntikkan ke gambar.",
            "Sigma kecil (5–10): gangguan ringan. Sigma besar (40–60): gambar sangat berpasir dan batas organ makin kabur.",
        ),
        (
            "Derau Salt-and-Pepper",
            "Rasio piksel berderau (0,01–0,25)",
            "0,05 (5%)",
            "Persentase piksel gambar yang diganti acak menjadi titik putih pekat (255) dan hitam pekat (0).",
            "0,01–0,05: bintik ringan–sedang. 0,15–0,25: bintik berat yang dapat mengecoh model klasifikasi jika tidak difilter Median.",
        ),
        (
            "Kontrol Uji",
            "Random seed (0–9999)",
            "42",
            "Kunci acak agar posisi bintik derau selalu identik setiap pengujian diulang.",
            "Gunakan angka yang sama (misal 42) agar perbandingan Median, Bilateral, dan CLAHE 100% adil pada pola derau yang sama.",
        ),
    ], columns=["Algoritma / Bagian", "Parameter Sidebar", "Default", "Arti Sederhana", "Efek Jika Nilai Kecil vs Besar"])
    st.dataframe(param_table, width="stretch", hide_index=True)

    st.markdown("### 3. Rumus Ringkas & Cara Membaca Metrik Evaluasi")
    metrics_table = pd.DataFrame([
        (
            "MSE (Mean Squared Error)",
            "MSE = (1 / N) · Σ (Asli − Hasil)²",
            "Makin kecil (→ 0) makin baik",
            "Rata-rata kuadrat selisih nilai piksel antara citra hasil filter dan citra asli (acuan).",
        ),
        (
            "PSNR (Peak Signal-to-Noise Ratio)",
            "PSNR = 10 · log₁₀(255² / MSE)  [dB]",
            "Makin tinggi (> 30 dB) makin baik",
            "Skor kebersihan sinyal dalam satuan desibel (dB). Dihitung langsung dari MSE; jika MSE = 0 maka PSNR tak hingga (∞).",
        ),
        (
            "SSIM (Structural Similarity)",
            "SSIM ∈ [0, 1] (Luminansi · Kontras · Struktur)",
            "Makin dekat ke 1,0 makin baik",
            "Mengukur kemiripan bentuk, kontras, dan garis tepi menurut persepsi mata manusia menggunakan jendela Gaussian 11×11.",
        ),
        (
            "Waktu Pemrosesan",
            "t = t_selesai − t_mulai  [ms]",
            "Makin kecil (cepat) makin baik",
            "Durasi eksekusi satu kali penyaringan dalam milidetik (seperseribu detik). Dipengaruhi ukuran gambar dan parameter.",
        ),
    ], columns=["Metrik", "Rumus Ringkas", "Patokan Terbaik", "Arti Sederhana"])
    st.dataframe(metrics_table, width="stretch", hide_index=True)

    st.markdown("### 4. Kamus Istilah Penting")
    glossary = pd.DataFrame([
        ("Grayscale 8-bit", "Format gambar hitam-putih keabuan dengan nilai setiap piksel dari 0 (hitam pekat) hingga 255 (putih terang)."),
        ("Citra Phantom Sintetis", "Gambar X-Ray dada buatan komputer yang 100% bersih dipakai sebagai kunci jawaban (citra acuan) agar PSNR/SSIM bisa diukur objektif."),
        ("DICOM (.dcm)", "Format berkas standar internasional yang dipakai mesin radiologi rumah sakit. Aplikasi mendukung baca DICOM 2D grayscale opsional."),
        ("Histogram Citra", "Grafik batang sebaran jumlah piksel dari gelap (0) ke terang (255). Berguna melihat apakah gambar pudar atau kontrasnya sudah merata."),
        ("MobileNetV2", "Model jaringan saraf tiruan (CNN) ringan yang diuji pada dataset publik Chest X-Ray untuk melihat dampak derau & filter terhadap kestabilan prediksi."),
        ("Grad-CAM & Kotak Fokus", "Peta panas warna merah-kuning dan kotak area yang menunjukkan bagian foto mana yang paling dilihat oleh model MobileNetV2."),
    ], columns=["Istilah", "Penjelasan Sederhana"])
    st.dataframe(glossary, width="stretch", hide_index=True)

    st.markdown("### 5. Ringkasan Cepat Pemilihan Filter")
    cheat = pd.DataFrame([
        ("Bintik hitam-putih tajam (Salt-and-Pepper)", "Median Filter", "Nilai tengah otomatis membuang piksel ekstrem 0 dan 255 tanpa menggeser piksel normal."),
        ("Bintik pasir halus merata (Gaussian)", "Bilateral Filter", "Menghaluskan area berpasir sambil menjaga batas tepi tulang tetap tajam."),
        ("Gambar pudar / kontras rendah (tanpa derau berat)", "CLAHE", "Memperjelas detail gelap-terang secara adaptif di tiap petak lokal (tile grid)."),
    ], columns=["Kondisi Citra", "Filter yang Disarankan", "Alasan Singkat"])
    st.dataframe(cheat, width="stretch", hide_index=True)

# V10 — Penyederhanaan Navigasi (1 Desember 2026)

- Hapus folder `pages/` yang menimbulkan halaman navigasi kosong `advanced` dan `guide` di sidebar Streamlit.
- Pindahkan isi panduan semula ke `ui/guide.py`: **tab Panduan & Istilah tetap tersedia**.
- Hapus tab UI **Eksperimen Lanjutan: Denoising + CLAHE**.
- Simpan `src/advanced.py` serta CSV historis untuk keterulangan tes/benchmark; fiturnya hanya disembunyikan dari dashboard.
- Tab **Analisis Otomatis** secara default dapat menggunakan `data/sample_xray/xray_toraks_asli.jpg`, dengan pilihan tetap menggunakan citra dari sidebar atau file upload. File JPG asli tidak diubah dan sumber/lisensinya masih perlu ditinjau sebelum disebarkan publik.
- Enam tab lainnya (Analisis Otomatis, Perbandingan Filter, Metrik & Grafik, Histogram, Uji Banyak Citra, Panduan & Istilah) beserta algoritma AI dan pengolahan citra tetap dipertahankan.

**Catatan penerapan patch**: ZIP tidak dapat menghapus berkas lama dengan mengekstrak saja. Jika memakai patch ke V9, hapus `pages/advanced.py`, `pages/guide.py`, dan `pages/__init__.py`. Jika memakai ZIP lengkap V10 tidak ada folder `pages`.

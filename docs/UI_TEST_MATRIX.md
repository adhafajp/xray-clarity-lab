# Matriks pemeriksaan UI/UX (manual, belum end-to-end terotomasi)

| Layar | Light | Dark | Sidebar terbuka/tertutup | Keyboard |
|---|---|---|---|---|
| Toolbar dan mode | Cek kontras switch | Cek label ☀️ | Cek panah header | Tab/Enter mengganti mode |
| Dropdown sumber/derau | Teks gelap pada latar terang | Terbaca | Tidak terpotong | Arrow/Enter |
| Uploader sidebar/batch | Tombol dan instruksi terbaca | Terbaca | Tidak terpotong | Pilih file |
| Before–After | Kiri Before; kanan After | Sama | Responsif | Panah menggeser wipe |
| ROI dan histogram | ROI jelas | ROI jelas | Responsif | Slider |
| AI model & fallback | Tidak memprediksi sebelum ditekan | Sama | Tidak salah klaim | Tombol analisis |
| DICOM dan batch | Error informatif tanpa pydicom | Sama | Sama | Uploader |

Target kontras teks WCAG AA (4.5:1 untuk teks biasa). CSS dinamis Streamlit bergantung versi; verifikasi visual dengan browser sebelum demo. Alur tema memakai CSS transition, namun Streamlit tetap me-rerun skrip; cache menghindari penghitungan inferensi yang sama.

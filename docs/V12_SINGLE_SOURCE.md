# V12 — Satu Sumber Citra dari Sidebar

Semua tab, termasuk **Analisis Otomatis**, membaca citra aktif dari panel **Sumber Citra** di sidebar.

- **Citra Contoh:** `Normal Contrast`, `Low Contrast`, `Local Opacity`, dan `Xray Toraks Asli` (berasal dari `data/sample_xray/xray_toraks_asli.jpg`).
- **Upload Sendiri:** unggah PNG/JPG/DICOM melalui uploader sidebar. Tidak ada uploader kedua di tab AI.
- **Analisis Otomatis:** mode visual, transparansi heatmap, tombol analisis, visualisasi, dan simulasi tetap tersedia. Hasil lama dinonaktifkan ketika isi gambar, nama file, atau revisi model berubah, tetapi tetap dapat dipakai saat hanya tema/opacity berubah.
- **Tanpa citra aktif:** aplikasi menampilkan instruksi memilih contoh atau upload di sidebar, bukan memakai fallback gambar lain secara diam-diam.

Sumber/lisensi gambar toraks JPG belum diverifikasi. Model/hasil AI bersifat eksperimental, non-klinis.

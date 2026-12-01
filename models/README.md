# Model Card — MobileNetV2, klasifikasi X-Ray dua kelas (eksperimental)

**Berat model:** `xray_mobilenetv2.pt` (disertakan dalam ZIP asli).
**SHA-256:** `842d2a4bab88198a5d10519661e2c9daf65dfa396c138bd80ec14493c45546c6`.
**Arsitektur:** `torchvision.models.mobilenet_v2(weights=None)` dengan classifier linear dua keluaran.
**Urutan kelas:** `[NORMAL, PNEUMONIA]` (ditolak apabila checkpoint berurutan berbeda).
**Pra-pemrosesan:** input grayscale -> 224×224 RGB triplet -> normalisasi ImageNet.
**Penjelasan visual:** Grad-CAM dari peta fitur terakhir, bukan segmentasi paru atau *lesion detection* tervalidasi.

## Batasan dan provenance

Model ini merupakan checkpoint yang disertakan pada ZIP sebelumnya. Dataset training, pembagian pasien, log training, lisensi yang terverifikasi, dan prediksi per-sampel **belum disertakan**. Karena itu kami **tidak dapat memastikan** generalisasi, kalibrasi, reliabilitas atau reproduksi klaim accuracy/F1 dari CSV lama. Angka `results/ai_evaluation_summary.csv` bersifat dokumentasi historis, bukan hasil audit model yang baru. File confusion matrix historis juga tidak cukup untuk menghitung ROC-AUC atau Brier score; perlu label dan skor per sampel.

Model dimuat dengan `torch.load(..., weights_only=True)`, memvalidasi kelas dan bentuk `state_dict`, serta dibatasi pada berkas lokal dari `models/`. Jangan menerima checkpoint dari sumber tidak dikenal. Jika mode AI tidak tersedia, fallback OpenCV hanya memetakan pola intensitas; **tidak memprediksi penyakit dan tidak mempunyai probabilitas diagnosis**.

## Validasi ulang yang diperlukan

1. Dapatkan set pengujian *patient-disjoint* dengan izin resmi; catat provenance dan kriteria inklusi.
2. Ekspor **prediksi per sampel** sebagai CSV `true_label,pred_label,score_pneumonia` (skor dalam 0–1).
3. Jalankan `python scripts/evaluate_ai_predictions.py predicted.csv --output results/ai_metrics_revalidated.json`.
4. Laporan akan menampilkan confusion counts, precision, sensitivity, specificity, FPR, balanced accuracy, F1, ROC-AUC (jika tersedia skor dan kedua kelas), Brier score dan ECE sebagai penilaian kalibrasi.
5. Jangan menafsirkan softmax sebagai keyakinan diagnosis. Kaji populasi, prevalensi, domain shift, variasi scanner, ketimpangan kelas dan bias.

## Pelatihan ulang

`notebooks/train_xray_mobilenetv2.ipynb` dan `scripts/train_cnn_colab.py` masih tersedia sebagai materi eksperimen. Pengunduhan dataset, hasil training, dan reproduksi evaluasi belum dilaksanakan pada rilis ini. Pengguna bertanggung jawab memastikan hak akses/redistribusi setiap dataset. Jangan mengganti checkpoint produksi sebelum evaluasi selesai.

# Data Uji XRay Clarity Lab — dokumentasi provenance (1 Desember 2026)

## Status dan batasan

Tiga `sample_xray_*.png` adalah **phantom sintetis yang dibuat oleh** `src/sample_generator.py`, **bukan** citra pasien. Satu JPG tambahan bernama `xray_toraks_asli.jpg` tersedia sebagai **contoh visual dengan sumber/lisensi yang belum diverifikasi**. Nama `asli` dalam nama file **bukan bukti asal klinis**. JPG ini **dikecualikan dari benchmark bawaan** sampai provenance dan hak redistribusinya dipastikan; evaluasi tambahan melalui `--include-extra` secara eksplisit tidak menandakan validasi lisensi.

| File | Resolusi (W×H) | Status | Hash SHA-256 |
|---|---:|---|---|
| sample_xray_normal_contrast.png | 512×512 | Phantom sintetis | `c942ca82d2bc7dc2f28320c35e3367caf7998d62214e17d791c6bce988f38dee` |
| sample_xray_low_contrast.png | 512×512 | Phantom sintetis | `f409c97e788f95bfbc622911ad57beef5ffcf84c8f4dbba1762c7666f26ae535` |
| sample_xray_local_opacity.png | 512×512 | Phantom sintetis | `4e24d0e9f937287404362cdcc56224b477a15afb34fc500039bc82c6344198d4` |
| xray_toraks_asli.jpg | 480×640 | **Asal/lisensi belum terverifikasi** | `21aaa92eb8aa580f55f80b221d6fc6ba960347e5bb7cf1b15104574d607b1e5a` |

**Tindak lanjut kelompok:** pemilik JPG harus memberikan halaman asal resmi, hak pakai/redistribusi, serta konfirmasi tidak terdapat identitas pasien. Jika tidak dapat diverifikasi, keluarkan JPG dari rilis publik GitHub sebelum push; file ini sengaja tidak dikategorikan sebagai dataset penelitian.

## Format dan DICOM

Aplikasi menerima PNG, JPG/JPEG, dan **DICOM single-frame MONOCHROME1/2 secara opsional**. Instal `pip install -r requirements-dicom.txt` untuk `.dcm`. Citra DICOM diubah menjadi *display grayscale* 8-bit untuk konsistensi pembelajaran; ini **tidak mempertahankan nilai DICOM asli**, dan bukan penampil radiologi klinis. DICOM multiframe dan berwarna ditolak. Metadata DICOM tidak disertakan dalam keluaran, namun identitas pasien dapat **tercetak langsung di piksel** sehingga harus diperiksa secara manual.

Ukuran upload maksimum 20 MB. Citra minimal 16×16; konversi grayscale dapat memengaruhi histogram, kontras dan hasil evaluasi. Waktu komputasi antar resolusi tidak boleh dibandingkan tanpa mencatat ukuran dan perangkat.

## Benchmark dan keterulangan

Benchmark dasar menggunakan **hanya tiga phantom** dan dua derau sintetis (Gaussian sigma 20, Salt-and-Pepper 5%), seed 42, dengan satu *warm-up* dan lima pengukuran waktu terpisah per metode. Hasil kualitas dihitung sekali untuk tiap citra/skenario/metode, bukan digandakan sebanyak pengulangan waktu.

```bash
python scripts/run_benchmark.py
python scripts/run_benchmark.py --multilevel --pipelines --output-dir results/multilevel
python scripts/run_benchmark.py --include-extra  # hanya setelah audit provenance JPG
python scripts/calibrate_noise.py
```

Hasil `benchmark_detail.csv` (metrik kualitas per citra), `benchmark_timing.csv` (repetisi waktu), `benchmark_timing_per_image.csv`, `benchmark_summary.csv`, dan `experiment_manifest.json` disimpan di folder output. `results/multilevel/` memuat pengujian 5 tingkat Gaussian dan 5 tingkat Salt-and-Pepper dengan dua pipeline gabungan. Itu tetap **eksperimen pada phantom sintetis**, bukan bukti efektivitas pada pasien.

MSE, PSNR, SSIM mengacu pada citra **sebelum penambahan derau buatan**, bukan *ground truth* klinis bebas derau. RMS contrast, Tenengrad, entropi dan korelasi tepi adalah metrik teknis pelengkap yang dapat meningkat akibat derau; **tidak membuktikan peningkatan diagnostik**. CNR dalam UI memerlukan pemilihan ROI objek/latar oleh pengguna, dengan definisi yang harus didokumentasikan.

## Pengumpulan dataset radiografi eksternal

**Tidak ada dataset klinis baru yang diunduh atau disertakan pada rilis ini.** Untuk uji lebih representatif, pilih dataset resmi yang syarat lisensinya diverifikasi. Pastikan pengambilan sampel dapat direproduksi, tidak terjadi kebocoran data pasien antar split, dan citra memiliki izin penggunaan. Jangan commit file yang berisiko mengandung identitas atau tidak memiliki izin redistribusi. Gunakan:

```bash
python scripts/import_dataset.py --src "D:\\dataset_berizin" --dataset "Nama dataset" --source-url "https://sumber-resmi" --license "Ketentuan lisensi yang diverifikasi" --ack-privacy-review
```

Output gambar di `data/private/processed/` dan metadata di `data/private/provenance.csv` **dikecualikan oleh `.gitignore`**. Pemeriksaan *burned-in identifiers* tetap tugas manusia. Apabila hasil dipakai untuk laporan, catat jumlah citra, kriteria inklusi/eksklusi, lisensi, versi, resolusi, split dan hash sumber. Gunakan data berlisensi jelas sebanyak mungkin; target 15–30 adalah titik awal praktis, bukan ukuran sampel yang menjamin kesimpulan.

## Privasi

Jangan gunakan aplikasi untuk diagnosis atau mengunggah data pasien beridentitas ke deployment publik. Pengolahan grayscale tidak menghapus tulisan pengenal yang sudah menjadi bagian piksel. Klasifikasi MobileNetV2 adalah fitur demonstrasi non-klinis yang terpisah dari filter klasik.

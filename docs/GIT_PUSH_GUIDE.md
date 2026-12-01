# Menggabungkan perubahan ke branch `main` GitHub

Repositori: https://github.com/adhafajp/xray-clarity-lab

**Sebaiknya gunakan ZIP patch** untuk repositori kolaborasi. ZIP full adalah snapshot untuk backup/run lokal, bukan pengganti folder `.git` dan bukan indikasi sudah tersinkron dengan perubahan terbaru dari GitHub.

## 1. Bersihkan workspace dan sinkronkan main dulu (CMD Windows)

```bat
cd /d "C:\Users\ASUS\Desktop\Project_Pengolahan_Citra\xray-clarity-lab"
git status
git switch main
git pull --ff-only origin main
```

Jika ada perubahan lokal yang belum dikomit, jangan lanjut sebelum disimpan/ditinjau. Jangan gunakan `git reset --hard` atau `git push --force` untuk proyek kolaborasi.

## 2. Ekstrak ZIP patch ke root proyek

Gunakan File Explorer, atau PowerShell berikut (**ganti path ZIP sesuai lokasi unduhan**):

```powershell
Expand-Archive -LiteralPath "C:\Users\ASUS\Downloads\xray_clarity_lab_v9_patch.zip" -DestinationPath "C:\Users\ASUS\Desktop\Project_Pengolahan_Citra\xray-clarity-lab" -Force
```

Patch berisi **path relatif root** seperti `app.py`, `src/detector.py`, `ui/guide.py`, dan seterusnya. Jangan sampai menjadi `xray-clarity-lab/xray-clarity-lab-main/app.py`.

**Jika kamu memasang V10 patch di atas V9**, hapus dua file navigasi otomatis berikut (beserta file `pages/__init__.py` jika ada):

```bat
if exist pages\advanced.py del pages\advanced.py
if exist pages\guide.py del pages\guide.py
if exist pages\__init__.py del pages\__init__.py
```

Tidak perlu menghapus `src/advanced.py` karena masih digunakan skrip benchmark dan tes historis. Pada proyek lengkap V10, folder `pages/` memang sudah tidak ada.

## 3. Uji perubahan

```bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-dicom.txt
python -m pytest -q
python -m streamlit run app.py
```

Tambahan AI opsional: `python -m pip install -r requirements-ai.txt`. Uji 6 tab, kedua tema, DICOM, batch, serta AI dan fallback. **Cek dulu status lisensi file `data/sample_xray/xray_toraks_asli.jpg` sebelum mem-push file tersebut ke repositori publik.**

## 4. Tinjau, commit dan push ke main

```bat
git status
git diff --stat
git add -A
git diff --cached --stat
git commit -m "feat: improve XRay filtering experiments, AI safety, UI and reproducible benchmarks"
git push origin main
git status
```

`git add -A` memasukkan seluruh perubahan, jadi periksa dulu `git diff --cached --stat` agar tidak mengirim file pribadi. `.gitignore` telah mencakup `data/private/` dan file DICOM, tetapi nama/jenis berkas pribadi lainnya mungkin tetap perlu diperiksa.

Jika `git push` ditolak karena branch `main` dilindungi, diperlukan PR sesuai aturan repositori. Jika ditolak karena divergensi, lakukan sinkronisasi terkontrol (`git fetch origin`, tinjau log/diff lalu rebase/merge dengan rekan), **jangan paksa push**.

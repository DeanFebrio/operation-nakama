# Operation Nakama

Pengenalan wajah karakter menggunakan Python, Haar Cascade, dan OpenCV LBPH. Menu lokal mengikuti soal `O272-MATH6168-ON01-00`: training/evaluasi, prediksi, dan Exit.

**Hasil uji lokal (Windows, Python 3.12.4):** model yang dilatih dengan parameter praktikum mengenali 16 dari 37 wajah uji dengan benar (43,24%). Tujuh dari 44 gambar uji dilewati karena wajah tidak terdeteksi. Prediksi `test/Luffy.jpg` dengan model baru menampilkan `Luffy 77.27%` di jendela `Predict Result`.

## Struktur

```text
operation-nakama/
├── dataset/                 # Subfolder per karakter
│   ├── Luffy/
│   └── Zoro/
├── test/                    # Gambar prediksi manual
├── outputs/                 # Dibuat saat program berjalan
├── .gitignore
├── requirements.txt
├── requirements-kaggle.txt
├── main.py                 # Menu, CLI, dan tampilan prediksi
├── faces.py                # Pembacaan gambar dan deteksi wajah
├── model.py                # Split, pelatihan, evaluasi, dan penyimpanan model
├── check.py
└── README.md
```

Setiap subfolder `dataset/` adalah satu kelas. Gambar dibaca langsung dari subfolder tersebut, bukan secara rekursif. Format: JPG, JPEG, PNG, BMP, WEBP, TIF, TIFF. Minimal dua gambar per kelas dan minimal satu wajah terdeteksi pada masing-masing bagian training/testing; lebih banyak gambar beragam sangat disarankan.

`test/` adalah tempat gambar prediksi manual. Evaluasi model tetap memakai 20% data **dari setiap kelas dalam `dataset/`**, bukan folder `test/`.

## Lokal: Windows PowerShell

Gunakan Python **3.12.4** sesuai soal dan Visual Studio Code bila diperlukan. Perintah `py -3.12` memilih instalasi Python 3.12 yang tersedia; cek versi lengkapnya.

```powershell
cd operation-nakama
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Aktivasi venv tidak wajib karena Python dipanggil langsung dari `.venv`. Jangan commit atau menyalin `.venv` ke mesin lain; buat ulang menggunakan requirements.

Linux/macOS dengan Python 3.12 terpasang:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

### Menu

```text
1. Train and test model
2. Predict
3. Exit
Input your choice >>
```

1. Pilih `1` untuk training, evaluasi, dan penyimpanan model.
2. Pilih `2`, lalu masukkan absolute path gambar. Di PowerShell, jalankan `(Resolve-Path .\test\Luffy.jpg).Path` dari folder proyek untuk mendapatkan path gambar contoh. Model diperiksa sebelum input gambar diminta.
3. Hasil disimpan sebagai `outputs/prediction.jpg` dan ditampilkan dalam jendela `Predict Result`. Tutup jendela atau tekan tombol keyboard saat jendela aktif untuk kembali ke menu.
4. Pilih `3` untuk menutup jendela dan mencetak `Nakama-tachi, sayonara.`.

### Perintah noninteraktif

```powershell
.\.venv\Scripts\python.exe main.py train --dataset dataset --output outputs
.\.venv\Scripts\python.exe main.py predict --image test/Luffy.jpg --output outputs
.\.venv\Scripts\python.exe main.py predict --image test/Luffy.jpg --output outputs --no-gui
```

Path relatif CLI dihitung dari direktori kerja terminal. Default dataset/output tanpa argumen dihitung dari lokasi `main.py`. Menu interaktif secara khusus mewajibkan absolute path gambar.

## Cara kerja dan interpretasi hasil

Baris `cv.cvtColor`, `face_cascade.detectMultiScale(gray, 1.2, 5)`, pembuatan LBPH, dan `model.train(face_list, np.array(label_list))` mengikuti Sesi 10 persis selain indentasi. Baris pemuatan XML dari `cv.data.haarcascades` mengikuti Sesi 11. Pemilihan satu wajah, split 80:20, evaluasi, penyimpanan model, dan menu disesuaikan dengan soal.

- Nama kelas dan file diurutkan. Setiap kelas dibagi dengan `split = int(len(files) * 0.8)`, lalu `files[:split]` dan `files[split:]`. Pembulatan mengikuti array slicing, sehingga jumlah kecil tidak selalu tepat 80%.
- Split dilakukan sebelum deteksi wajah; file tidak dipindahkan antarbagian setelah deteksi gagal.
- Gambar diubah menjadi grayscale; Haar Cascade mendeteksi wajah. Jika beberapa wajah ditemukan, hanya wajah terbesar dipakai.
- Crop disamakan menjadi 200 × 200 piksel. Wajah serta label training/testing disimpan dalam list sebelum training LBPH.
- File rusak dan gambar tanpa wajah dilaporkan lalu dilewati. Jika suatu kelas tidak lagi memiliki wajah training atau testing, training dihentikan agar kelas tidak hilang diam-diam.
- `Average Accuracy = prediksi benar / jumlah wajah uji yang berhasil diproses × 100%`. Ini akurasi keseluruhan sampel yang dievaluasi, bukan probabilitas prediksi gambar tunggal. Jumlah gambar dilewati ikut dilaporkan.
- LBPH mengembalikan **jarak**: lebih kecil berarti lebih mirip. Gambar menampilkan nama dan persentase seperti `Luffy 80.92%`, sesuai format contoh soal. Terminal menyebut persentase ini sebagai skor tampilan: `100 / (1 + distance / 100)`. Skor ini tidak terkalibrasi dan tidak menunjukkan probabilitas atau akurasi evaluasi.
- Model selalu memilih kelas terdekat yang dikenal. Belum ada ambang penolakan karakter tidak dikenal; tambahkan hanya setelah ada data validasi untuk kalibrasi.
- Model dan label disimpan bersama dalam `outputs/model-<id>/model.yml` dan `labels.json`. `outputs/current.txt` menunjuk generasi aktif. Penunjuk diganti setelah kedua file tersimpan; generasi lama dipertahankan. Salin seluruh folder output untuk memindahkan model.
- `prediction.jpg` diganti setiap prediksi berhasil. Salin jika ingin menyimpan hasil sebelumnya.

Haar Cascade bawaan diperoleh dari `cv2.data.haarcascades`; tidak perlu mengunduh XML terpisah. LBPH berjalan pada CPU; GPU tidak diperlukan.

## Kaggle Notebook

Kaggle menggunakan Python bawaan runtime, bukan `.venv` lokal. Catat versinya; runtime Kaggle belum tentu Python 3.12.4. Gunakan lokal untuk memenuhi versi dan jendela desktop yang disebut soal.

### 1. Siapkan input dan kode

- Unggah `dataset/` dan `test/` sebagai Kaggle Dataset privat, kemudian pilih **Add Input**.
- Unggah `main.py`, `faces.py`, `model.py`, dan `requirements-kaggle.txt` ke folder input kode yang sama, atau clone repositori ke `/kaggle/working/operation-nakama`.
- Contoh berikut menganggap kode berada pada `/kaggle/working/operation-nakama`. Sesuaikan path dengan lokasi sebenarnya.
- Ganti `nama-dataset` pada contoh dengan nama input Kaggle milikmu. Pastikan struktur folder cocok.

### 2. Instal dependency

Jalankan sebelum mengimpor `cv2` atau `numpy`. Instalasi membutuhkan internet aktif pada notebook, atau wheel yang sudah diunggah sebagai input offline. Jangan campur beberapa distribusi OpenCV dalam satu lingkungan karena semuanya memakai namespace `cv2`.

```python
import sys
print(sys.version)

%pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
%pip install -r /kaggle/working/operation-nakama/requirements-kaggle.txt
```

Restart kernel/session setelah instalasi jika NumPy/OpenCV sudah dimuat. Pin NumPy dapat berbenturan dengan paket lain pada runtime Kaggle; gunakan notebook khusus proyek ini. Jika versi Python runtime tidak didukung wheel dependency tersebut, diperlukan penyesuaian pin dan pengujian ulang; jangan menganggap instalasi berhasil tanpa memeriksa output.

### 3. Training

```python
!python /kaggle/working/operation-nakama/main.py train --dataset /kaggle/input/nama-dataset/dataset --output /kaggle/working/outputs
```

`/kaggle/input` bersifat read-only. Model dan hasil harus ditulis ke `/kaggle/working`.

### 4. Prediksi tanpa GUI

```python
!python /kaggle/working/operation-nakama/main.py predict --image /kaggle/input/nama-dataset/test/Luffy.jpg --output /kaggle/working/outputs --no-gui
```

Setelah perintah prediksi berhasil:

```python
from IPython.display import Image, display

display(Image(filename="/kaggle/working/outputs/prediction.jpg"))
```

Kaggle tidak mendukung jendela desktop `cv2.imshow()`. Tampilan inline merupakan adaptasi Kaggle; lokal tetap menampilkan jendela sesuai soal. Simpan versi notebook dengan output atau unduh seluruh folder `/kaggle/working/outputs` agar model tidak hilang saat sesi berakhir.

## Git

`.gitignore` mengecualikan `dataset/`, `test/`, `.venv/`, dan `outputs/`. Repositori belum diinisialisasi otomatis.

Jalankan dari `operation-nakama/` bila ingin membuat repositori:

```powershell
git init
git check-ignore dataset/Luffy/example.jpg test/example.jpg
git add .gitignore main.py faces.py model.py check.py requirements.txt requirements-kaggle.txt README.md
git status --short
```

Periksa daftar staged sebelum commit. `.gitignore` tidak otomatis menghapus file yang sudah pernah dilacak Git.

## Pemeriksaan opsional

Pemeriksaan lulus pada Python 3.12.4. Untuk menjalankannya kembali:

```powershell
.\.venv\Scripts\python.exe check.py
```

`check.py` memeriksa split tanpa overlap, penyimpanan/pemuatan model memakai gambar sintetis, dan penolakan pasangan label yang tidak cocok. Pemeriksaan ini bukan pengganti pengujian dataset nyata, menu, atau GUI.

## Troubleshooting

| Masalah | Tindakan |
| --- | --- |
| `cv2.face` tidak tersedia | Gunakan OpenCV **contrib**, hapus varian OpenCV lain dari lingkungan yang sama |
| Model belum ditemukan | Jalankan training; gunakan `--output` yang sama untuk prediksi |
| Wajah tidak terdeteksi | Gunakan wajah frontal yang jelas; Haar Cascade dapat gagal pada ilustrasi, pose ekstrem, atau gambar kecil |
| Kelas tidak memiliki wajah train/test | Periksa gambar yang dilaporkan; tambahkan/perbaiki data kelas tersebut |
| GUI gagal di server/Kaggle | Pakai requirements headless dan `--no-gui` |
| Absolute path ditolak | Masukkan path lengkap yang sesuai OS saat memakai menu |
| Akurasi rendah | Periksa kualitas crop, keragaman gambar, dan label; jangan memakai data uji untuk melatih model |

## Pengumpulan dan referensi

Repo Git dan paket pengumpulan berbeda: walaupun dataset/aset diabaikan Git, soal meminta seluruh jawaban, aset yang digunakan, serta dokumentasi proyek berisi referensi aset dan penjelasan penggunaan. Siapkan dokumen `*.doc` sesuai ketentuan; README ini tidak otomatis menggantikannya. Kode ini belum membuat dokumen tersebut.

Referensi umum yang tercantum pada soal:

- https://www.pinterest.com
- https://www.instagram.com
- Google Images search results

Referensi teknis:

- https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html
- https://docs.opencv.org/4.x/df/d25/classcv_1_1face_1_1LBPHFaceRecognizer.html

Sumber spesifik masing-masing aset belum tersedia dalam brief. Catat URL asli gambar yang benar-benar digunakan pada dokumentasi pengumpulan; jangan mengarang referensi.

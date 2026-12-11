# Panduan Proyek Regime Pasar (HMM)

## Isi paket
| File | Fungsi |
|---|---|
| sp500_2012_2026.csv | Dataset mentah |
| Proyek_HMM_Regime.ipynb | Notebook Colab, tinggal dijalankan |
| hmm_regime_laporan.py | Kode yang sama dalam bentuk skrip |

## Dataset
- Isi: harga penutupan harian indeks S&P 500
- Periode: 3 Januari 2012 s.d. 13 November 2026
- Jumlah: 3.739 baris, kolom Date dan Close
- Sumber: Yahoo Finance (^GSPC) melalui yfinance, diunduh 11 Desember 2026
- Setelah fitur dibentuk: 3.729 baris (18 Januari 2012 s.d. 13 November 2026)

## Fitur
- r = ln(Close hari ini / Close kemarin)
- v = simpangan baku r selama 10 hari terakhir

## Cara menjalankan
1. Buka colab.research.google.com, pilih Upload, lalu pilih Proyek_HMM_Regime.ipynb.
2. Klik Runtime > Run all.
3. Saat diminta, unggah sp500_2012_2026.csv.
4. Tunggu sampai ketiga grafik muncul.

## Pembagian data untuk uji
- Latih: 2012-2018 (1.750 hari)
- Uji: 2019-2026 (1.979 hari)
- Tabel 4.1 sampai 4.3 memakai seluruh data 2012-2026.

## Metrik evaluasi
- Kecocokan model: log-likelihood, AIC, BIC (Tabel 4.3).
- Klasifikasi (Tabel 4.7): accuracy, precision, recall, F1, log-loss pada 2019-2026.
- Labelnya PROKSI: hari t+1 disebut bergejolak jika |r| > 0,00935 (persentil 80 data latih).
  Ini bukan label regime yang benar. Jelaskan hal ini saat presentasi.

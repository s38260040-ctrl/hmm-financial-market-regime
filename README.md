# Analisis Regime Pasar Finansial dengan Gaussian Hidden Markov Model

Tugas Besar Matematika Sains Data 1, Program Studi Kecerdasan Buatan, Universitas Bunda Mulia.

Anggota: Dyllan Alexander Siauw, Davina Kurniawan, Kania Meiliana, Marcel Halim.

## Isi repositori
| File | Fungsi |
|---|---|
| `Proyek_HMM_Regime.ipynb` | Notebook Colab |
| `hmm_regime_laporan.py` | Kode yang sama dalam bentuk skrip |
| `sp500_2012_2026.csv` | Dataset |
| `PANDUAN.md` | Penjelasan dataset, fitur, dan evaluasi |

## Dataset
Harga penutupan harian S&P 500 (`^GSPC`), 3 Januari 2012 sampai 13 November 2026 (3.739 hari bursa), dari Yahoo Finance melalui `yfinance`.

## Cara menjalankan
Di Google Colab: unggah notebook, pilih **Runtime > Run all**, lalu unggah CSV saat diminta.

Di komputer sendiri:

```bash
pip install hmmlearn scikit-learn matplotlib seaborn scipy pandas
python hmm_regime_laporan.py
```

## Hasil utama
| Regime | Simpangan baku harian | Peluang bertahan |
|---|---|---|
| Volatilitas rendah | 0,00520 | 96,6% |
| Volatilitas sedang | 0,00994 | 94,4% |
| Volatilitas tinggi | 0,02236 | 95,4% |

Uji luar sampel 2019–2026 (deteksi hari bergejolak, memakai label proksi): accuracy 0,655, precision 0,443, recall 0,679, F1 0,536, log-loss 0,569. Accuracy HMM paling rendah dibanding metode pembanding, sedangkan recall dan F1-nya paling tinggi.

Simulasi sampai 2030 adalah skenario, bukan ramalan harga.

"""Menghasilkan seluruh angka dan grafik Bab IV.
  pip install hmmlearn scikit-learn matplotlib seaborn scipy pandas
  python hmm_regime_laporan.py            # membaca sp500_2012_2026.csv
  python hmm_regime_laporan.py --yahoo    # unduh langsung dari Yahoo Finance
"""
import argparse
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, norm
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score)
from sklearn.mixture import GaussianMixture

logging.getLogger("hmmlearn").setLevel(logging.ERROR)
LABEL = ["Vol. Rendah", "Vol. Sedang", "Vol. Tinggi"]
WARNA = ["#5cb85c", "#f0ad4e", "#d9534f"]


class MarketRegimeForecaster:
    SKALA = 100  # fitur dalam persen, agar prior hmmlearn tidak dominan

    def __init__(self, n_seed=10):
        self.n_seed = n_seed

    def muat(self, yahoo=False):
        if yahoo:
            import yfinance as yf
            raw = yf.download("^GSPC", start="2012-01-01", end="2026-11-14", progress=False)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            close = raw["Close"]
        else:
            close = pd.read_csv("sp500_2012_2026.csv", index_col="Date", parse_dates=True)["Close"]
        df = pd.DataFrame({"Close": close})
        df["r"] = np.log(df.Close / df.Close.shift(1))
        df["v"] = df.r.rolling(10).std()
        return df.dropna()

    def latih(self, X, k):
        """Beberapa inisialisasi, ambil log-likelihood tertinggi."""
        hasil = []
        for seed in range(self.n_seed):
            try:
                m = GaussianHMM(k, covariance_type="full", n_iter=500, random_state=seed).fit(X)
                hasil.append((m.score(X), seed, m))
            except ValueError:
                pass
        _, self.seed_terbaik, model = max(hasil, key=lambda t: t[0])
        return model

    @staticmethod
    def peta_label(m):
        """state asli -> 0 (tenang), 1, 2 (bergejolak), menurut varians return."""
        return np.argsort(np.argsort(m.covars_[:, 0, 0]))

    @staticmethod
    def filter(m, X):
        """P(state_t | data sampai t), tanpa memakai data masa depan."""
        lb = np.column_stack([multivariate_normal.logpdf(X, m.means_[i], m.covars_[i])
                              for i in range(m.n_components)])
        lA = np.log(m.transmat_ + 1e-300)
        a = np.log(m.startprob_ + 1e-300) + lb[0]
        out = [a - logsumexp(a)]
        for t in range(1, len(X)):
            a = logsumexp(out[-1][:, None] + lA, axis=0) + lb[t]
            out.append(a - logsumexp(a))
        return np.exp(out)

    def monte_carlo(self, m, state_awal, hari, n=10000, seed=0):
        g = np.random.default_rng(seed)
        cum = m.transmat_.cumsum(axis=1)
        mu = m.means_[:, 0] / self.SKALA
        sd = np.sqrt(m.covars_[:, 0, 0]) / self.SKALA
        s = np.full(n, state_awal)
        total = np.zeros(n)
        jalur = np.empty((hari, 5))
        for t in range(hari):
            s = np.minimum((g.random(n)[:, None] > cum[s]).sum(axis=1), m.n_components - 1)
            total += g.normal(mu[s], sd[s])
            jalur[t] = np.percentile(np.exp(total), [5, 25, 50, 75, 95])
        return jalur


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--yahoo", action="store_true")
    a, _ = p.parse_known_args()  # abaikan argumen bawaan Colab/Jupyter
    f = MarketRegimeForecaster()
    df = f.muat(a.yahoo)
    X = df[["r", "v"]].values * f.SKALA
    n = len(X)
    print(f"Data: {n} hari, {df.index[0].date()} s.d. {df.index[-1].date()}")

    print("\n[Tabel 4.3] state, parameter, logL, rata-rata NLL, AIC, BIC")
    for k in range(1, 6):
        m = f.latih(X, k)
        ll = m.score(X) + n * 2 * np.log(f.SKALA)  # kembali ke skala asli
        q = (k - 1) + k * (k - 1) + 2 * k + 3 * k
        print(k, q, round(ll, 2), round(-ll / n, 4), round(2 * q - 2 * ll, 2),
              round(q * np.log(n) - 2 * ll, 2))

    m = f.latih(X, 3)
    seed_utama = f.seed_terbaik
    peta = f.peta_label(m)
    urut = np.argsort(peta)
    s = peta[m.predict(X)]
    print("\n[Tabel 4.1]")
    for i in range(3):
        sub = df.r[s == i]
        print(f"{LABEL[i]} mean {sub.mean():+.5f} std {sub.std():.5f} hari {len(sub)}")
    A = m.transmat_[np.ix_(urut, urut)]
    print("\n[Tabel 4.2]\n", A.round(3), "\nDurasi:", np.round(1 / (1 - np.diag(A)), 1))

    tr = df.index < "2019-01-01"
    mt = f.latih(X[tr], 3)
    kini = f.peta_label(mt)[f.filter(mt, X).argmax(axis=1)]
    besok = df.r.shift(-1).values
    print(f"\n[Tabel 4.4] latih {tr.sum()} hari, uji {(~tr).sum()} hari")
    for i in range(3):
        q = ~tr & (kini == i) & ~np.isnan(besok)
        print(LABEL[i], q.sum(), f"{besok[q].mean():+.5f} {besok[q].std():.5f}")

    awal = df.Close.loc["2020-02-19"]
    t = df.index[(df.index > "2020-02-19") & (kini == 2)][0]
    print(f"COVID-19: volatilitas tinggi terdeteksi {t.date()}, "
          f"indeks {df.Close.loc[t] / awal - 1:+.1%} dari 19 Feb 2020")

    # Evaluasi klasifikasi luar sampel dengan label proksi
    ambang = np.quantile(np.abs(df.r[tr]), 0.80)
    uji = ~tr & ~np.isnan(besok)
    y = (np.abs(besok[uji]) > ambang).astype(int)
    peta_t = f.peta_label(mt)
    urut_t = np.argsort(peta_t)

    def peluang(mean, var):  # P(|r| > ambang) untuk tiap komponen Gaussian
        mu, sd = mean / f.SKALA, np.sqrt(var) / f.SKALA
        return norm.cdf(-ambang, mu, sd) + norm.sf(ambang, mu, sd)

    p_hmm = f.filter(mt, X) @ mt.transmat_ @ peluang(mt.means_[:, 0], mt.covars_[:, 0, 0])
    gmm = GaussianMixture(3, covariance_type="full", n_init=10, random_state=42).fit(X[tr])
    g_var = gmm.covariances_[:, 0, 0]
    p_gmm = gmm.predict_proba(X) @ peluang(gmm.means_[:, 0], g_var)
    batas_v = np.quantile(df.v[tr], 0.80)
    model = {
        "HMM (regime tinggi)": (kini == 2, p_hmm),
        "Gaussian Mixture": (gmm.predict(X) == g_var.argmax(), p_gmm),
        "Ambang volatilitas": (df.v.values > batas_v, None),
        "Selalu tenang": (np.zeros(n, bool), np.full(n, (np.abs(df.r[tr]) > ambang).mean())),
    }
    print(f"\n[Tabel 4.7] ambang |r| = {ambang:.5f}, kejadian pada data uji {y.mean():.1%}")
    for nama, (pred, prob) in model.items():
        d = pred[uji].astype(int)
        ll = "-" if prob is None else f"{log_loss(y, prob[uji]):.4f}"
        print(f"{nama:<20} acc {accuracy_score(y, d):.3f} prec {precision_score(y, d, zero_division=0):.3f} "
              f"rec {recall_score(y, d):.3f} F1 {f1_score(y, d):.3f} logloss {ll}")

    cm = confusion_matrix(y, (kini == 2)[uji].astype(int))
    print("Confusion matrix HMM:", cm.tolist())
    plt.figure(figsize=(5.6, 4.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Tenang", "Bergejolak"],
                yticklabels=["Tenang", "Bergejolak"])
    plt.xlabel("Prediksi")
    plt.ylabel("Aktual (hari t+1)")
    plt.tight_layout()
    plt.savefig("gambar_4_4.png", dpi=220)
    plt.close()

    # log-likelihood tiap iterasi Baum-Welch dari model utama
    riwayat = np.array(m.monitor_.history) + n * 2 * np.log(f.SKALA)
    plt.figure(figsize=(9, 3.6))
    plt.plot(range(1, len(riwayat) + 1), riwayat, marker=".")
    plt.xlabel("Iterasi Baum-Welch")
    plt.ylabel("Log-likelihood")
    plt.tight_layout()
    plt.savefig("gambar_4_5.png", dpi=220)
    plt.close()
    print(f"Konvergensi: {len(riwayat)} iterasi, logL {riwayat[0]:.2f} -> {riwayat[-1]:.2f}, seed {seed_utama}")

    print("\n[Tabel 4.5] tanpa skala vs skala x100 (seed 42)")
    mentah = df[["r", "v"]].values
    label = []
    for nama, Y in (("tanpa skala", mentah), ("skala x100", X)):
        m1 = GaussianHMM(3, covariance_type="full", n_iter=200, random_state=42).fit(Y)
        z = f.peta_label(m1)[m1.predict(Y)]
        label.append(z)
        for i in range(3):
            print(nama, LABEL[i], f"std {df.r[z == i].std():.4f} hari {(z == i).sum()}")
    print(f"Hari dengan regime berbeda: {(label[0] != label[1]).mean():.1%}")
    rentang = []
    for seed in range(10):
        m1 = GaussianHMM(3, covariance_type="full", n_iter=200, random_state=seed).fit(mentah)
        z = m1.predict(mentah)
        terendah = min(range(3), key=lambda i: df.r[z == i].mean())
        rentang.append(int((z == terendah).sum()))
    print("Tanpa skala, hari pada state mean terendah (10 seed):", min(rentang), "-", max(rentang))

    plt.figure(figsize=(12, 4.8))
    for i in range(3):
        plt.scatter(df.index[s == i], df.Close[s == i], s=4, c=WARNA[i], label=LABEL[i])
    plt.ylabel("Harga penutupan")
    plt.legend()
    plt.tight_layout()
    plt.savefig("gambar_4_1.png", dpi=220)
    plt.close()

    plt.figure(figsize=(6.5, 4.6))
    sns.heatmap(A, annot=True, fmt=".3f", cmap="YlGnBu", xticklabels=LABEL, yticklabels=LABEL)
    plt.xlabel("Ke")
    plt.ylabel("Dari")
    plt.tight_layout()
    plt.savefig("gambar_4_2.png", dpi=220)
    plt.close()

    tgl = pd.bdate_range(df.index[-1] + pd.Timedelta(days=1), "2030-12-31")
    jalur = f.monte_carlo(m, m.predict(X)[-1], len(tgl)) * df.Close.iloc[-1]
    print("\n[Proyeksi 2030] P5/25/50/75/95:", jalur[-1].round(0), "harga awal", df.Close.iloc[-1])
    plt.figure(figsize=(12, 4.8))
    plt.plot(df.index, df.Close, color="black", lw=1, label="Historis")
    plt.fill_between(tgl, jalur[:, 0], jalur[:, 4], alpha=0.2, label="Rentang 5-95%")
    plt.fill_between(tgl, jalur[:, 1], jalur[:, 3], alpha=0.35, label="Rentang 25-75%")
    plt.plot(tgl, jalur[:, 2], label="Median 10.000 lintasan")
    plt.ylabel("Harga penutupan")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig("gambar_4_3.png", dpi=220)
    plt.close()


def pemeriksaan_tambahan():
    """Tabel 4.8, kurtosis, model latih, kestabilan seed, dan laju proyeksi."""
    f = MarketRegimeForecaster()
    df = f.muat()
    X = df[["r", "v"]].values * f.SKALA
    m = f.latih(X, 3)
    urut = np.argsort(f.peta_label(m))
    print("\n[Tabel 4.8] parameter emisi (skala asli)")
    for nama, i in zip(LABEL, urut):
        mu = m.means_[i] / f.SKALA
        C = m.covars_[i]
        sd = np.sqrt(np.diag(C)) / f.SKALA
        rho = C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])
        print(f"{nama} mu_r {mu[0]:+.5f} mu_v {mu[1]:.5f} sd_r {sd[0]:.5f} sd_v {sd[1]:.5f} rho {rho:.3f}")
    print("Peluang awal:", np.round(m.startprob_[urut], 3))

    s = f.peta_label(m)[m.predict(X)]
    print("Kurtosis berlebih: semua", round(df.r.kurt(), 2),
          "| per regime", [round(float(df.r[s == i].kurt()), 2) for i in range(3)])

    tr = df.index < "2019-01-01"
    mt = f.latih(X[tr], 3)
    urut_t = np.argsort(f.peta_label(mt))
    print("Simpangan baku return model latih 2012-2018:",
          np.round(np.sqrt(mt.covars_[urut_t, 0, 0]) / f.SKALA, 4))

    besok = df.r.shift(-1).values
    uji = ~tr & ~np.isnan(besok)
    y = (np.abs(besok[uji]) > np.quantile(np.abs(df.r[tr]), 0.80)).astype(int)
    print("Kestabilan uji luar sampel (seed, recall, F1):")
    for seed in range(f.n_seed):
        try:
            q = GaussianHMM(3, covariance_type="full", n_iter=500, random_state=seed).fit(X[tr])
        except ValueError:
            continue
        d = (f.peta_label(q)[f.filter(q, X).argmax(axis=1)] == 2)[uji].astype(int)
        print(seed, round(recall_score(y, d), 3), round(f1_score(y, d), 3))

    tahun = (pd.Timestamp("2030-12-31") - df.index[-1]).days / 365.25
    lama = (df.index[-1] - df.index[0]).days / 365.25
    print("Laju per tahun: median proyeksi", f"{(12208 / df.Close.iloc[-1]) ** (1 / tahun) - 1:.1%}",
          "| historis", f"{(df.Close.iloc[-1] / df.Close.iloc[0]) ** (1 / lama) - 1:.1%}")


if __name__ == "__main__":
    main()
    pemeriksaan_tambahan()

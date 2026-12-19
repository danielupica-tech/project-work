"""
genera_dati.py
Crea il file dati_domanda.csv con 36 mesi (gennaio 2024 - dicembre 2026)
di domanda simulata per quattro articoli con andamenti diversi:

  - Panettone Tradizionale 1 kg  -> stagionale, picco fisso a Natale
  - Colomba Artigianale 1 kg     -> stagionale, picco legato alla Pasqua (data mobile)
  - Creme Spalmabili             -> trend crescente
  - Confetture 360 g             -> stazionario (domanda stabile)

I dati sono inventati ma coerenti con un'impresa dolciaria artigianale.
Il seme casuale e' fisso: rilanciando lo script si ottiene sempre lo stesso file.
"""

import numpy as np
import pandas as pd
from dateutil.easter import easter

rng = np.random.default_rng(2024)
mesi = pd.date_range("2024-01-01", periods=36, freq="MS")


def rumore(valori, percentuale):
    """Aggiunge una variazione casuale del +/- percentuale."""
    return valori * (1 + rng.normal(0, percentuale, len(valori)))


# 1. Panettone: stesso profilo ogni anno (Natale ha data fissa)
profilo_panettone = [2700, 350, 250, 250, 250, 250, 250, 400, 400, 2700, 13500, 17800]
panettone = rumore(np.tile(profilo_panettone, 3).astype(float), 0.06)

# 2. Colomba: le vendite si concentrano nei 42 giorni prima di Pasqua.
#    Si calcola un peso per ogni giorno e poi si somma per mese:
#    se Pasqua cade a fine marzo, il picco finisce a marzo; se cade ad aprile, ad aprile.
vendite_stagione = 22000
colomba = np.full(36, 250.0)  # vendite di base fuori stagione
for anno in [2024, 2025, 2026]:
    pasqua = pd.Timestamp(easter(anno))
    giorni = pd.date_range(pasqua - pd.Timedelta(days=42), pasqua)
    giorni_a_pasqua = (pasqua - giorni).days.to_numpy()
    pesi = np.exp(-giorni_a_pasqua / 12)  # piu' vicino a Pasqua = piu' vendite
    pesi = pesi / pesi.sum()
    for giorno, peso in zip(giorni, pesi):
        indice_mese = (giorno.year - 2024) * 12 + giorno.month - 1
        colomba[indice_mese] += vendite_stagione * peso
colomba = rumore(colomba, 0.06)

# 3. Creme spalmabili: crescita costante di circa 50 pezzi al mese
creme = rumore(4700 + 50 * np.arange(36), 0.05)

# 4. Confetture: domanda stabile intorno ai 3.000 pezzi al mese
confetture = rumore(np.full(36, 3000.0), 0.07)

dati = pd.DataFrame({
    "data": mesi.strftime("%Y-%m-%d"),
    "panettone_tradizionale_1kg": panettone,
    "colomba_artigianale_1kg": colomba,
    "creme_spalmabili": creme,
    "confetture_360g": confetture,
})
colonne = dati.columns[1:]
dati[colonne] = dati[colonne].clip(lower=0).round().astype(int)
dati.to_csv("dati_domanda.csv", index=False)
print(dati.to_string(index=False))

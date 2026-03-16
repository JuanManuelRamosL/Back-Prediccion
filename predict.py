"""
🎾 TENNIS MATCH PREDICTOR
=========================
Sistema combinado: ELO por superficie + XGBoost + features avanzadas

Dependencias:
    pip install pandas numpy scikit-learn joblib xgboost

Dataset: https://github.com/JeffSackmann/tennis_atp
Archivos: atp_matches_YYYY.csv (sin sufijo _qual, _futures, _doubles)
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
from collections import defaultdict
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SURFACES    = ["Hard", "Clay", "Grass", "Carpet"]
MODEL_PATH  = "tennis_model.pkl"

# Columnas reales del dataset Sackmann → nombre interno del script
COL_MAP = {
    "w_ace":    "winner_aces",
    "l_ace":    "loser_aces",
    "w_df":     "winner_df",
    "l_df":     "loser_df",
    "w_svpt":   "winner_svpt",
    "l_svpt":   "loser_svpt",
    "w_1stIn":  "winner_1stIn",
    "l_1stIn":  "loser_1stIn",
    "w_1stWon": "winner_1stWon",
    "l_1stWon": "loser_1stWon",
    "w_2ndWon": "winner_2ndWon",
    "l_2ndWon": "loser_2ndWon",
    # ranking y edad ya vienen con ese nombre en Sackmann
}
RANK_COLS = ["winner_rank", "loser_rank"]
AGE_COLS  = ["winner_age", "loser_age"]
# Peso por nivel de torneo (Grand Slam vale más que ATP 250)
LEVEL_WEIGHT = {"G": 4.0, "M": 3.0, "A": 2.0, "D": 1.5, "F": 3.5, "C": 1.0}
STAT_COLS = list(COL_MAP.values())



# Funciones a nivel de módulo para defaultdict (necesario para serialización con pickle)
def _default_elo():    return 1500
def _default_elo_surf(): return defaultdict(_default_elo)
def _default_h2h():    return [0, 0]
def _default_int_dict(): return defaultdict(int)
def _default_list_dict(): return defaultdict(list)

# ─────────────────────────────────────────────
# ELO
# ─────────────────────────────────────────────

class EloSystem:
    DEFAULT_ELO = 1500
    K_FACTOR    = 32

    def __init__(self):
        self.elo_general    = defaultdict(_default_elo)
        self.elo_surface    = defaultdict(_default_elo_surf)
        self.matches_played = defaultdict(int)

    def expected_score(self, a, b):
        return 1 / (1 + 10 ** ((b - a) / 400))

    def update(self, winner, loser, surface):
        ea = self.expected_score(self.elo_general[winner], self.elo_general[loser])
        k  = self.K_FACTOR / (1 + self.matches_played[winner] / 250)
        self.elo_general[winner] += k * (1 - ea)
        self.elo_general[loser]  += k * (0 - (1 - ea))
        ea_s = self.expected_score(self.elo_surface[winner][surface],
                                   self.elo_surface[loser][surface])
        self.elo_surface[winner][surface] += self.K_FACTOR * (1 - ea_s)
        self.elo_surface[loser][surface]  += self.K_FACTOR * (0 - (1 - ea_s))
        self.matches_played[winner] += 1
        self.matches_played[loser]  += 1

    def get_elo(self, player, surface=None):
        if surface:
            return 0.6 * self.elo_surface[player][surface] + 0.4 * self.elo_general[player]
        return self.elo_general[player]

    def win_probability(self, a, b, surface=None):
        return self.expected_score(self.get_elo(a, surface), self.get_elo(b, surface))


# ─────────────────────────────────────────────
# FEATURE BUILDER — vectorizado, sin bucle O(n²)
# ─────────────────────────────────────────────

def build_features_fast(df):
    """
    Construye el dataset de features de forma eficiente:
    - ELO incremental (un solo pase)
    - Forma reciente: media móvil de victorias (expanding window)
    - H2H: acumulado por par de jugadores
    - Stats de saque: media móvil por jugador
    Todo en O(n) sin recorrer el historial completo en cada fila.
    """
    n = len(df)
    surf_enc = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3}

    # Arrays de salida
    age_diff        = np.zeros(n)
    rank_diff       = np.zeros(n)
    streak_diff     = np.zeros(n)   # racha actual (+ ganando, - perdiendo)
    form_w5_diff    = np.zeros(n)   # forma ponderada últimos 5 partidos
    form_w5_s_diff  = np.zeros(n)   # ídem en esta superficie
    elo_diff_gen  = np.zeros(n)
    elo_diff_surf = np.zeros(n)
    form_diff     = np.zeros(n)
    form_diff_s   = np.zeros(n)
    h2h_rate      = np.full(n, 0.5)
    ace_diff      = np.zeros(n)
    df_diff       = np.zeros(n)
    exp_diff      = np.zeros(n)
    surface_arr   = np.zeros(n, dtype=int)

    # Estado acumulado por jugador
    elo       = EloSystem()
    wins      = defaultdict(int)      # victorias totales
    played    = defaultdict(int)      # partidos totales
    wins_surf = defaultdict(_default_int_dict)
    play_surf = defaultdict(_default_int_dict)
    ace_sum   = defaultdict(float)
    ace_cnt   = defaultdict(int)
    df_sum    = defaultdict(float)
    df_cnt    = defaultdict(int)
    h2h       = defaultdict(_default_h2h)  # h2h[(a,b)] = [wins_a, wins_b]
    rank_last  = {}   # último ranking conocido por jugador
    age_last   = {}   # última edad conocida por jugador
    streak     = defaultdict(int)          # racha: + ganando, - perdiendo
    recent5    = defaultdict(list)         # últimos 5 resultados (1=W,0=L)
    recent5_s  = defaultdict(_default_list_dict)  # ídem por superficie

    for i, row in enumerate(df.itertuples(index=False)):
        w      = row.winner_name
        l      = row.loser_name
        surf   = row.surface if row.surface in SURFACES else "Hard"
        s_enc  = surf_enc.get(surf, 0)

        # ELO antes del partido
        elo_diff_gen[i]  = elo.get_elo(w)       - elo.get_elo(l)
        elo_diff_surf[i] = elo.get_elo(w, surf)  - elo.get_elo(l, surf)
        exp_diff[i]      = elo.matches_played[w] - elo.matches_played[l]

        # Forma (win rate hasta este momento)
        wr_w = wins[w] / played[w] if played[w] > 0 else 0.5
        wr_l = wins[l] / played[l] if played[l] > 0 else 0.5
        form_diff[i] = wr_w - wr_l

        ws_w = wins_surf[w][surf] / play_surf[w][surf] if play_surf[w][surf] > 0 else 0.5
        ws_l = wins_surf[l][surf] / play_surf[l][surf] if play_surf[l][surf] > 0 else 0.5
        form_diff_s[i] = ws_w - ws_l

        # H2H (clave ordenada para que (a,b) y (b,a) sean el mismo par)
        key = tuple(sorted([w, l]))
        hw, hl = h2h[key]
        total_h2h = hw + hl
        if total_h2h > 0:
            # si w es el primero en la key, hw son sus victorias; sino hl
            h2h_rate[i] = (hw / total_h2h) if key[0] == w else (hl / total_h2h)

        # Racha actual
        streak_diff[i] = streak[w] - streak[l]

        # Forma ponderada últimos 5 (cada victoria reciente pesa más)
        def weighted_form(hist):
            if not hist: return 0.5
            weights = [1.5**k for k in range(len(hist))]  # más reciente pesa más
            return sum(r*w for r,w in zip(reversed(hist), weights)) / sum(weights)

        r5w = recent5[w][-5:]; r5l = recent5[l][-5:]
        form_w5_diff[i] = weighted_form(r5w) - weighted_form(r5l)

        r5ws = list(recent5_s[w][surf])[-5:]; r5ls = list(recent5_s[l][surf])[-5:]
        form_w5_s_diff[i] = weighted_form(r5ws) - weighted_form(r5ls)

        # Edad (jugador más joven tiene ventaja a largo plazo)
        aw = age_last.get(w, 27.0)
        al = age_last.get(l, 27.0)
        age_diff[i] = aw - al   # negativo = ganador es más joven

        # Ranking (menor = mejor; diff negativa = favorito el ganador)
        rw = rank_last.get(w, 200.0)
        rl = rank_last.get(l, 200.0)
        rank_diff[i] = rw - rl   # negativo si w está mejor rankeado

        # Stats de saque
        ace_w = ace_sum[w] / ace_cnt[w] if ace_cnt[w] > 0 else 0
        ace_l = ace_sum[l] / ace_cnt[l] if ace_cnt[l] > 0 else 0
        ace_diff[i] = ace_w - ace_l

        df_w = df_sum[w] / df_cnt[w] if df_cnt[w] > 0 else 0
        df_l = df_sum[l] / df_cnt[l] if df_cnt[l] > 0 else 0
        df_diff[i] = df_w - df_l

        surface_arr[i] = s_enc

        # ── Actualizar estado DESPUÉS de registrar features ──
        elo.update(w, l, surf)

        wins[w]  += 1
        played[w] += 1
        played[l] += 1
        wins_surf[w][surf]  += 1
        play_surf[w][surf]  += 1
        play_surf[l][surf]  += 1

        if key[0] == w:
            h2h[key][0] += 1
        else:
            h2h[key][1] += 1

        # Actualizar racha
        streak[w] = streak[w] + 1 if streak[w] >= 0 else 1
        streak[l] = streak[l] - 1 if streak[l] <= 0 else -1

        # Actualizar forma reciente ponderada
        recent5[w].append(1); recent5[l].append(0)
        recent5_s[w][surf].append(1); recent5_s[l][surf].append(0)

        # Actualizar ranking y edad
        rank_last[w] = row.winner_rank
        rank_last[l] = row.loser_rank
        age_last[w]  = row.winner_age
        age_last[l]  = row.loser_age

        if row.winner_aces > 0 or ace_cnt[w] > 0:
            ace_sum[w] += row.winner_aces; ace_cnt[w] += 1
        if row.loser_aces > 0 or ace_cnt[l] > 0:
            ace_sum[l] += row.loser_aces;  ace_cnt[l] += 1
        if row.winner_df > 0 or df_cnt[w] > 0:
            df_sum[w] += row.winner_df; df_cnt[w] += 1
        if row.loser_df > 0 or df_cnt[l] > 0:
            df_sum[l] += row.loser_df;  df_cnt[l] += 1

    features = pd.DataFrame({
        "age_diff":          age_diff,
        "rank_diff":         rank_diff,
        "streak_diff":       streak_diff,
        "form_w5_diff":      form_w5_diff,
        "form_w5_surf_diff": form_w5_s_diff,
        "elo_diff_general":  elo_diff_gen,
        "elo_diff_surface":  elo_diff_surf,
        "form_diff":         form_diff,
        "form_diff_surface": form_diff_s,
        "h2h_rate":          h2h_rate,
        "ace_diff":          ace_diff,
        "df_diff":           df_diff,
        "exp_diff":          exp_diff,
        "surface":           surface_arr,
        "label":             1,
    })
    return features, elo, age_last   # devolvemos también el ELO final y edades



# ─────────────────────────────────────────────
# PREDICTOR PRINCIPAL
# ─────────────────────────────────────────────

class TennisPredictor:

    def __init__(self):
        self.df      = None
        self.elo     = EloSystem()
        self.model   = None
        self.scaler  = StandardScaler()
        self.trained = False
        # estado acumulado para predicción en tiempo real
        self._wins      = defaultdict(int)
        self._played    = defaultdict(int)
        self._wins_surf = defaultdict(_default_int_dict)
        self._play_surf = defaultdict(_default_int_dict)
        self._ace_sum   = defaultdict(float)
        self._ace_cnt   = defaultdict(int)
        self._df_sum    = defaultdict(float)
        self._df_cnt    = defaultdict(int)
        self._h2h       = defaultdict(_default_h2h)
        self._rank_last = defaultdict(lambda: 200.0)
        self._age_last  = {}
        self._streak    = defaultdict(int)
        self._recent5   = defaultdict(list)
        self._recent5_s = defaultdict(_default_list_dict)

    # ── Carga ────────────────────────────────────────────────────────────

    def load_from_csv(self, *paths):
        dfs = [pd.read_csv(p, low_memory=False) for p in paths]
        self.df = pd.concat(dfs, ignore_index=True)

        # Renombrar columnas Sackmann → nombres internos
        self.df.rename(columns=COL_MAP, inplace=True)

        self.df["tourney_date"] = pd.to_datetime(
            self.df["tourney_date"], format="%Y%m%d", errors="coerce"
        )
        self.df.dropna(subset=["tourney_date", "winner_name", "loser_name"], inplace=True)
        self.df.sort_values("tourney_date", inplace=True)
        self.df.reset_index(drop=True, inplace=True)

        # Asegurar columnas de stats con valores numéricos
        for col in STAT_COLS:
            if col not in self.df.columns:
                self.df[col] = 0.0
            else:
                self.df[col] = pd.to_numeric(self.df[col], errors="coerce").fillna(0.0)

        # Edad (rellenar con 27 = promedio del tour si no hay dato)
        for col in AGE_COLS:
            if col not in self.df.columns:
                self.df[col] = 27.0
            else:
                self.df[col] = pd.to_numeric(self.df[col], errors="coerce").fillna(27.0)

        # Ranking ATP (valores más bajos = mejor jugador; rellenar ausentes con 200)
        for col in RANK_COLS:
            if col not in self.df.columns:
                self.df[col] = 200.0
            else:
                self.df[col] = pd.to_numeric(self.df[col], errors="coerce").fillna(200.0)

        # Normalizar superficie
        self.df["surface"] = self.df["surface"].fillna("Hard")

        print(f"✅ Cargados {len(self.df):,} partidos desde {len(paths)} archivo(s).")

    # ── Entrenamiento ────────────────────────────────────────────────────

    def train(self, force_retrain=False):
        """
        - Primera vez: entrena y guarda el modelo en disco (~1-2 min con datos reales).
        - Siguientes veces: carga el modelo guardado en segundos.
        - force_retrain=True: reentrena aunque exista el archivo guardado.
        """
        if self.df is None:
            raise ValueError("Primero cargá datos con load_from_csv()")

        if not force_retrain and os.path.exists(MODEL_PATH):
            print(f"💾 Modelo encontrado en '{MODEL_PATH}', cargando...")
            saved = joblib.load(MODEL_PATH)
            self.model        = saved["model"]
            self.scaler       = saved["scaler"]
            self.elo          = saved["elo"]
            self._wins        = saved["wins"]
            self._played      = saved["played"]
            self._wins_surf   = saved["wins_surf"]
            self._play_surf   = saved["play_surf"]
            self._ace_sum     = saved["ace_sum"]
            self._ace_cnt     = saved["ace_cnt"]
            self._df_sum      = saved["df_sum"]
            self._df_cnt      = saved["df_cnt"]
            self._h2h         = saved["h2h"]
            self._rank_last   = saved.get("rank_last", {})
            self._age_last    = saved.get("age_last", {})
            self._streak      = saved.get("streak", defaultdict(int))
            self._recent5     = saved.get("recent5", defaultdict(list))
            self._recent5_s   = saved.get("recent5_s", defaultdict(_default_list_dict))
            self.trained      = True
            print("✅ Modelo cargado. (Usá force_retrain=True para reentrenar con datos nuevos)")
            return

        print("🤖 Construyendo features (método rápido)...")
        feat_df, elo_final, age_final = build_features_fast(self.df)
        self._age_last = age_final
        self.elo = elo_final

        # Reconstruir estado acumulado para predicciones futuras
        self._rebuild_state()

        # Dataset balanceado: perspectiva ganador (label=1) + perdedor (label=0)
        inverse = feat_df.copy()
        for col in ["age_diff", "rank_diff", "streak_diff", "form_w5_diff",
                    "form_w5_surf_diff", "elo_diff_general", "elo_diff_surface",
                    "form_diff", "form_diff_surface", "ace_diff", "df_diff", "exp_diff"]:
            inverse[col] = -inverse[col]
        inverse["h2h_rate"] = 1 - inverse["h2h_rate"]
        inverse["label"]    = 0

        full = pd.concat([feat_df, inverse]).sample(frac=1, random_state=42).reset_index(drop=True)
        feature_cols = [c for c in full.columns if c != "label"]
        X = full[feature_cols].values
        y = full["label"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        self.scaler.fit(X_train)
        Xtr = self.scaler.transform(X_train)
        Xte = self.scaler.transform(X_test)

        print("⚡ Entrenando XGBoost...")
        self.model = XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1.0,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        self.model.fit(
            Xtr, y_train,
            eval_set=[(Xte, y_test)],
            verbose=False,
        )
        preds = (self.model.predict_proba(Xte)[:, 1] > 0.5).astype(int)
        acc = accuracy_score(y_test, preds)
        print(f"\n✅ Modelo entrenado | Precisión en test: {acc:.1%}")
        self.trained = True

        joblib.dump({
            "model":      self.model,
            "scaler":     self.scaler,
            "elo":        self.elo,
            "wins":       self._wins,
            "played":     self._played,
            "wins_surf":  self._wins_surf,
            "play_surf":  self._play_surf,
            "ace_sum":    self._ace_sum,
            "ace_cnt":    self._ace_cnt,
            "df_sum":     self._df_sum,
            "df_cnt":     self._df_cnt,
            "h2h":        self._h2h,
            "rank_last":  self._rank_last,
            "age_last":   self._age_last,
            "streak":     self._streak,
            "recent5":    self._recent5,
            "recent5_s":  self._recent5_s,
        }, MODEL_PATH)
        print(f"💾 Modelo guardado en '{MODEL_PATH}' — la próxima vez carga en segundos.")

    def _rebuild_state(self):
        """Reconstruye el estado acumulado de cada jugador para usar en predict()."""
        wins = defaultdict(int); played = defaultdict(int)
        wins_surf = defaultdict(_default_int_dict)
        play_surf = defaultdict(_default_int_dict)
        ace_sum = defaultdict(float); ace_cnt = defaultdict(int)
        df_sum  = defaultdict(float); df_cnt  = defaultdict(int)
        h2h       = defaultdict(_default_h2h)
        rank_last = {}
        age_last  = {}
        streak    = defaultdict(int)
        recent5   = defaultdict(list)
        recent5_s = defaultdict(_default_list_dict)

        for row in self.df.itertuples(index=False):
            w, l = row.winner_name, row.loser_name
            surf = row.surface if row.surface in SURFACES else "Hard"
            key  = tuple(sorted([w, l]))

            wins[w] += 1; played[w] += 1; played[l] += 1
            wins_surf[w][surf] += 1
            play_surf[w][surf] += 1; play_surf[l][surf] += 1

            if key[0] == w: h2h[key][0] += 1
            else:           h2h[key][1] += 1

            ace_sum[w] += row.winner_aces; ace_cnt[w] += 1
            ace_sum[l] += row.loser_aces;  ace_cnt[l] += 1
            df_sum[w]  += row.winner_df;   df_cnt[w]  += 1
            df_sum[l]  += row.loser_df;    df_cnt[l]  += 1
            rank_last[w] = row.winner_rank; rank_last[l] = row.loser_rank
            age_last[w]  = row.winner_age;  age_last[l]  = row.loser_age
            streak[w] = streak[w]+1 if streak[w]>=0 else 1
            streak[l] = streak[l]-1 if streak[l]<=0 else -1
            recent5[w].append(1); recent5[l].append(0)
            recent5_s[w][surf].append(1); recent5_s[l][surf].append(0)

        self._rank_last = rank_last;  self._age_last  = age_last
        self._streak    = streak
        self._recent5   = recent5;    self._recent5_s = recent5_s
        self._wins = wins; self._played = played
        self._wins_surf = wins_surf; self._play_surf = play_surf
        self._ace_sum = ace_sum; self._ace_cnt = ace_cnt
        self._df_sum = df_sum;   self._df_cnt  = df_cnt
        self._h2h = h2h

    # ── Predicción ───────────────────────────────────────────────────────

    def predict(self, player_a, player_b, surface="Hard", rank_a=None, rank_b=None, age_a=None, age_b=None):
        if not self.trained:
            raise ValueError("Primero entrená el modelo con train()")
        if surface not in SURFACES:
            raise ValueError(f"Surface debe ser uno de: {SURFACES}")

        surf_enc = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3}[surface]
        elo_prob = self.elo.win_probability(player_a, player_b, surface)

        def form(p):
            return self._wins[p] / self._played[p] if self._played[p] > 0 else 0.5
        def form_s(p, s):
            return self._wins_surf[p][s] / self._play_surf[p][s] if self._play_surf[p][s] > 0 else 0.5
        def ace(p):
            return self._ace_sum[p] / self._ace_cnt[p] if self._ace_cnt[p] > 0 else 0
        def dfs(p):
            return self._df_sum[p] / self._df_cnt[p] if self._df_cnt[p] > 0 else 0

        key = tuple(sorted([player_a, player_b]))
        hw, hl = self._h2h[key]
        total  = hw + hl
        if total == 0:
            h2h_r = 0.5
        else:
            h2h_r = (hw / total) if key[0] == player_a else (hl / total)

        # Usar ranking manual si se provee, si no el último conocido del CSV
        rw = float(rank_a) if rank_a is not None else self._rank_last.get(player_a, 200.0)
        rl = float(rank_b) if rank_b is not None else self._rank_last.get(player_b, 200.0)
        # Edad: usar override si se provee, sino último conocido del CSV
        aw = float(age_a) if age_a is not None else self._age_last.get(player_a, 27.0)
        al = float(age_b) if age_b is not None else self._age_last.get(player_b, 27.0)

        def weighted_form(hist):
            if not hist: return 0.5
            weights = [1.5**k for k in range(len(hist))]
            return sum(r*w for r,w in zip(reversed(hist), weights)) / sum(weights)

        r5a = list(self._recent5[player_a])[-5:]
        r5b = list(self._recent5[player_b])[-5:]
        r5as = list(self._recent5_s[player_a][surface])[-5:]
        r5bs = list(self._recent5_s[player_b][surface])[-5:]

        features = np.array([[
            aw - al,
            rw - rl,
            self._streak[player_a] - self._streak[player_b],
            weighted_form(r5a) - weighted_form(r5b),
            weighted_form(r5as) - weighted_form(r5bs),
            self.elo.get_elo(player_a)         - self.elo.get_elo(player_b),
            self.elo.get_elo(player_a, surface) - self.elo.get_elo(player_b, surface),
            form(player_a)    - form(player_b),
            form_s(player_a, surface) - form_s(player_b, surface),
            h2h_r,
            ace(player_a)  - ace(player_b),
            dfs(player_a)  - dfs(player_b),
            self.elo.matches_played[player_a] - self.elo.matches_played[player_b],
            surf_enc,
        ]])

        ml_prob      = self.model.predict_proba(self.scaler.transform(features))[0][1]
        final_prob_a = 0.55 * elo_prob + 0.45 * ml_prob
        final_prob_b = 1 - final_prob_a
        winner       = player_a if final_prob_a >= final_prob_b else player_b
        win_prob     = max(final_prob_a, final_prob_b)

        h2h_a = hw if key[0] == player_a else hl
        h2h_b = hl if key[0] == player_a else hw

        return {
            "player_a": player_a, "player_b": player_b, "surface": surface,
            "predicted_winner": winner,
            "prob_a": round(final_prob_a * 100, 1),
            "prob_b": round(final_prob_b * 100, 1),
            "confidence": "Alta" if win_prob > 0.70 else ("Media" if win_prob > 0.58 else "Baja"),
            "details": {
                "age_a":          aw,
                "age_b":          al,
                "rank_a":         int(rw),
                "rank_b":         int(rl),
                "elo_a":          round(self.elo.get_elo(player_a, surface), 1),
                "elo_b":          round(self.elo.get_elo(player_b, surface), 1),
                "elo_prob_a":     round(elo_prob * 100, 1),
                "ml_prob_a":      round(ml_prob * 100, 1),
                "form_a":         round(form(player_a) * 100, 1),
                "form_b":         round(form(player_b) * 100, 1),
                "form_a_surface": round(form_s(player_a, surface) * 100, 1),
                "form_b_surface": round(form_s(player_b, surface) * 100, 1),
                "h2h": f"{h2h_a}-{h2h_b} ({player_a}/{player_b})",
                "h2h_total": total,
            }
        }

    def print_prediction(self, player_a, player_b, surface="Hard", rank_a=None, rank_b=None, age_a=None, age_b=None):
        r = self.predict(player_a, player_b, surface, rank_a=rank_a, rank_b=rank_b, age_a=age_a, age_b=age_b)
        d = r["details"]
        w = r["predicted_winner"]
        l = r["player_b"] if w == r["player_a"] else r["player_a"]
        pw = r["prob_a"] if w == r["player_a"] else r["prob_b"]
        pl = 100 - pw
        conf_icon = {"Alta": "🟢", "Media": "🟡", "Baja": "🔴"}[r["confidence"]]
        sep = "─" * 48
        print(f"\n  🎾  {player_a}  vs  {player_b}  |  {surface}")
        print(f"  {sep}")
        print(f"  🏆  {w}  gana  ({pw:.1f}%)")
        print(f"      {l}  pierde ({pl:.1f}%)")
        bar_w = "█" * int(pw / 2)
        bar_l = "█" * int(pl / 2)
        print(f"  {bar_w}")
        print(f"  {bar_l}")
        age_str = f"  |  Edad: {d['age_a']:.0f} vs {d['age_b']:.0f}" if d['age_a'] else ''
        print(f"  {conf_icon}  Confianza: {r['confidence']}  |  H2H: {d['h2h']}  |  Ranking: #{d['rank_a']} vs #{d['rank_b']}{age_str}")
        print(f"  {sep}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  🎾 TENNIS MATCH PREDICTOR  —  Datos Reales ATP")
    print("=" * 60)

    predictor = TennisPredictor()

    predictor.load_from_csv(
   
        "atp_matches_2016.csv",
        "atp_matches_2017.csv",
        "atp_matches_2018.csv",
        "atp_matches_2019.csv",
        "atp_matches_2020.csv",
        "atp_matches_2021.csv",
        "atp_matches_2022.csv",
        "atp_matches_2023.csv",
        "atp_matches_2024.csv",
        "atp_matches_2025.csv",
    )

    # Primera vez: entrena y guarda (1-3 min).
    # Siguientes veces: carga en segundos.
    # Con datos nuevos: predictor.train(force_retrain=True)
    predictor.train()

    # ── Rankings ATP actuales (actualizar según corresponda) ──────────
    # Cuanto más actualizado el ranking, más precisa la predicción.
    # Formato: (jugador_a, jugador_b, superficie, rank_a, rank_b)
    # Formato: (jugador_a, jugador_b, superficie)                          — solo nombre
    #          (jugador_a, jugador_b, superficie, rank_a, rank_b)           — con ranking
    #          (jugador_a, jugador_b, superficie, rank_a, rank_b, age_a, age_b) — completo
    matchups = [
        ("Alexander Zverev",   "Jannik Sinner",    "Clay"),

    ]

    for matchup in matchups:
        p1, p2, surf = matchup[0], matchup[1], matchup[2]
        r1    = matchup[3] if len(matchup) > 3 else None
        r2    = matchup[4] if len(matchup) > 4 else None
        age_a = matchup[5] if len(matchup) > 5 else None
        age_b = matchup[6] if len(matchup) > 6 else None
        predictor.print_prediction(p1, p2, surf, rank_a=r1, rank_b=r2, age_a=age_a, age_b=age_b)
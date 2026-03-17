"""
🎾 TENNIS PREDICTOR — API
=========================
Correr con:
    uvicorn api:app --reload

Endpoints:
    GET  /        → health check
    GET  /docs-ui → documentación visual
    POST /predict → predicción
"""


from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from predict import TennisPredictor


app = FastAPI(title="Tennis Predictor API", version="1.0")

# ── Middleware CORS ──────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Permite todos los orígenes
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Carga el modelo UNA sola vez al arrancar ──────────────────────
predictor = TennisPredictor()
predictor.load_from_csv(
    "atp_matches_2015.csv",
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
predictor.train()


# ── Schema del request ────────────────────────────────────────────

class PredictRequest(BaseModel):
    player_a: str
    player_b: str
    surface:  str   = "Hard"         # Hard | Clay | Grass | Carpet
    rank_a:   Optional[int]   = None
    rank_b:   Optional[int]   = None
    age_a:    Optional[float] = None
    age_b:    Optional[float] = None


# ── Helpers para convertir numpy → Python nativo ─────────────────

def fl(v):
    return round(float(v), 1) if v is not None else None

def it(v):
    return int(v) if v is not None else None




@app.get("/")
def root():
    return {"status": "ok", "message": "🎾 Tennis Predictor API corriendo"}


@app.get("/docs-ui", response_class=FileResponse)
def docs_ui():
    return FileResponse("index.html", media_type="text/html")


@app.post("/predict")
def predict(req: PredictRequest):
    try:
        result = predictor.predict(
            player_a = req.player_a,
            player_b = req.player_b,
            surface  = req.surface,
            rank_a   = req.rank_a,
            rank_b   = req.rank_b,
            age_a    = req.age_a,
            age_b    = req.age_b,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    d      = result["details"]
    winner = result["predicted_winner"]
    loser  = result["player_b"] if winner == result["player_a"] else result["player_a"]

    return {
        "winner":      winner,
        "loser":       loser,
        "prob_winner": fl(result["prob_a"] if winner == result["player_a"] else result["prob_b"]),
        "prob_loser":  fl(result["prob_b"] if winner == result["player_a"] else result["prob_a"]),
        "confidence":  result["confidence"],
        "surface":     result["surface"],
        "details": {
            "elo_a":          fl(d["elo_a"]),
            "elo_b":          fl(d["elo_b"]),
            "elo_prob_a":     fl(d["elo_prob_a"]),
            "ml_prob_a":      fl(d["ml_prob_a"]),
            "rank_a":         it(d["rank_a"]),
            "rank_b":         it(d["rank_b"]),
            "age_a":          fl(d["age_a"]),
            "age_b":          fl(d["age_b"]),
            "form_a":         fl(d["form_a"]),
            "form_b":         fl(d["form_b"]),
            "form_a_surface": fl(d["form_a_surface"]),
            "form_b_surface": fl(d["form_b_surface"]),
            "h2h":            str(d["h2h"]),
            "h2h_total":      it(d["h2h_total"]),
        }
    }
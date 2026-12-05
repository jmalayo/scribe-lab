import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier

from shared.eval.data import load_questions
from shared.ingest import get_embedder
from shared.router import CORPUS, RouteClassifier
from shared.settings import settings
from shared.tracking import log_metrics, tracked_run

EXP = "enrutador_v1"
STAGE = "router"
RESULTS_DIR = Path("experiments/router/results") / EXP
ROUTER_SET = "shared/eval/router/preguntas_enrutador.csv"
LR_C_GRID = (1.0, 10.0, 100.0)
KNN_K_GRID = (5, 10)
THRESHOLDS = tuple(round(t, 2) for t in np.arange(0.0, 0.96, 0.05))
LEARNING_FRACTIONS = (0.25, 0.5, 1.0)
CV_FOLDS = 5
MIN_ACCURACY_OTHER = 0.90
SEED = 42


def encode(embedder, texts: list[str]) -> np.ndarray:

    return np.asarray(embedder.encode(texts, normalize_embeddings=True), dtype=np.float32)


def make_lr(c: float) -> LogisticRegression:

    return LogisticRegression(C=c, max_iter=5000)


def make_knn(k: int) -> KNeighborsClassifier:

    return KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="distance")


def cv_probabilities(model, X: np.ndarray, y: np.ndarray) -> np.ndarray:

    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    return cross_val_predict(model, X, y, cv=folds, method="predict_proba")


def route_with_threshold(classes: np.ndarray, probs: np.ndarray, threshold: float) -> np.ndarray:

    return np.where(probs.max(axis=1) >= threshold, classes[probs.argmax(axis=1)], CORPUS)


def choose_threshold(classes: np.ndarray, oof: np.ndarray, y: np.ndarray) -> dict:

    best = None
    others = y != CORPUS

    for threshold in THRESHOLDS:

        routed = route_with_threshold(classes, oof, threshold)
        deviated = int(((routed != CORPUS) & ~others).sum())
        accuracy = float((routed[others] == y[others]).mean())

        if deviated == 0 and (best is None or accuracy > best["acierto_otras_cv"]):
            best = {"umbral": threshold, "acierto_otras_cv": round(accuracy, 4), "desvios_cv": deviated}

    return best or {"umbral": THRESHOLDS[-1], "acierto_otras_cv": None, "desvios_cv": None}


def choose_hyperparameter(make, grid, X: np.ndarray, y: np.ndarray) -> tuple:

    scores = {}

    for value in grid:
        model = make(value)
        oof = cv_probabilities(model, X, y)
        classes = np.array(sorted(set(y)))
        scores[value] = float((classes[oof.argmax(axis=1)] == y).mean())

    best = max(scores, key=scores.get)

    return best, {str(k): round(v, 4) for k, v in scores.items()}


def evaluate(routed_set: np.ndarray, y_set: np.ndarray, routed_135: np.ndarray, test: np.ndarray, hard: np.ndarray) -> dict:

    others = test & (y_set != CORPUS)
    hard_corpus = hard & (y_set == CORPUS)
    deviated_hard = int((routed_set[hard_corpus] != CORPUS).sum())
    deviated_135 = int((routed_135 != CORPUS).sum())
    deviated_test = int((routed_set[test & (y_set == CORPUS)] != CORPUS).sum())

    return {
        "acierto_test": round(float((routed_set[test] == y_set[test]).mean()), 4),
        "acierto_test_n": f"{int((routed_set[test] == y_set[test]).sum())}/{int(test.sum())}",
        "acierto_dificiles": round(float((routed_set[hard] == y_set[hard]).mean()), 4),
        "acierto_dificiles_n": f"{int((routed_set[hard] == y_set[hard]).sum())}/{int(hard.sum())}",
        "acierto_otras_rutas_test": round(float((routed_set[others] == y_set[others]).mean()), 4),
        "desvios_135": deviated_135,
        "desvios_dificiles_corpus": deviated_hard,
        "desvios_test_corpus": deviated_test,
        "desvios_contenido": deviated_135 + deviated_hard,
        "n_contenido": len(routed_135) + int(hard_corpus.sum()),
        "desvios_135_por_ruta": pd.Series(routed_135[routed_135 != CORPUS]).value_counts().to_dict(),
    }


def per_route(routed: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:

    rows = {}

    for route in sorted(set(y)):
        predicted = routed[mask] == route
        actual = y[mask] == route
        hits = int((predicted & actual).sum())
        rows[route] = {
            "precision": round(hits / predicted.sum(), 4) if predicted.sum() else None,
            "recall": round(hits / actual.sum(), 4) if actual.sum() else None,
            "n": int(actual.sum()),
        }

    return rows


def confusion(routed: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:

    table = pd.crosstab(pd.Series(y[mask], name="real"), pd.Series(routed[mask], name="predicha"))

    return {real: {k: int(v) for k, v in row.items() if v} for real, row in table.iterrows()}


def learning_curve(make, X: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray) -> dict:

    curve = {}
    train_idx = np.flatnonzero(train)

    for fraction in LEARNING_FRACTIONS:

        rng = random.Random(SEED)
        chosen = []

        for route in sorted(set(y[train_idx])):
            ids = [i for i in train_idx if y[i] == route]
            rng.shuffle(ids)
            chosen.extend(ids[: max(2, round(len(ids) * fraction))])

        model = make().fit(X[chosen], y[chosen])
        curve[str(fraction)] = {
            "n_entrenamiento": len(chosen),
            "acierto_test": round(float((model.predict(X[test]) == y[test]).mean()), 4),
        }

    return curve


def decision(arm: dict, reference: float) -> dict:

    metrics = arm["metricas"]
    checks = {
        "cero_desvios_contenido": metrics["desvios_contenido"] == 0,
        "acierto_otras_rutas_minimo": metrics["acierto_otras_rutas_test"] >= MIN_ACCURACY_OTHER,
        "supera_referencia_lexica_sin_umbral": arm["sin_umbral"]["acierto_test"] > reference,
    }

    return {"criterios": checks, "se_adopta": all(checks.values())}


def run_tfidf(df: pd.DataFrame, y: np.ndarray, train: np.ndarray, test: np.ndarray, hard: np.ndarray, q135: list[str]) -> dict:

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    model = make_lr(10.0).fit(vectorizer.fit_transform(df["pregunta"][train]), y[train])
    routed_set = model.predict(vectorizer.transform(df["pregunta"]))
    routed_135 = model.predict(vectorizer.transform(q135))

    return {
        "params": {"vectorizador": "tfidf char_wb 2-5", "C": 10.0, "umbral": None},
        "metricas": evaluate(routed_set, y, routed_135, test, hard),
    }


def run_embedding_arm(name: str, make, grid, X, y, X135, train, test, hard) -> tuple[dict, object, float]:

    value, cv_scores = choose_hyperparameter(make, grid, X[train], y[train])
    model = make(value)
    oof = cv_probabilities(model, X[train], y[train])
    classes = np.array(sorted(set(y[train])))
    threshold = choose_threshold(classes, oof, y[train])
    model.fit(X[train], y[train])

    probs_set = model.predict_proba(X)
    probs_135 = model.predict_proba(X135)
    without = evaluate(classes[probs_set.argmax(1)], y, classes[probs_135.argmax(1)], test, hard)
    routed_set = route_with_threshold(classes, probs_set, threshold["umbral"])
    routed_135 = route_with_threshold(classes, probs_135, threshold["umbral"])
    evaluated = test | hard

    arm = {
        "params": {"hiperparametro": value, "cv_acierto": cv_scores, **threshold},
        "sin_umbral": without,
        "metricas": evaluate(routed_set, y, routed_135, test, hard),
        "por_ruta": per_route(routed_set, y, evaluated),
        "confusion": confusion(routed_set, y, evaluated),
        "curva_aprendizaje": learning_curve(lambda: make(value), X, y, train, test),
    }

    return arm, model, threshold["umbral"]


def run_real_corpus_variant(X, y, X135, train, test, hard, c: float) -> dict:

    ids = list(range(len(X135)))
    random.Random(SEED).shuffle(ids)
    halves = [sorted(ids[::2]), sorted(ids[1::2])]
    results = {}

    for threshold in (0.0, 0.4, 0.5, 0.6):

        deviated_135 = 0
        deviated_test = []
        accuracy = []

        for fit_half, eval_half in ((halves[0], halves[1]), (halves[1], halves[0])):

            model = make_lr(c).fit(
                np.vstack([X[train], X135[fit_half]]),
                np.concatenate([y[train], [CORPUS] * len(fit_half)]),
            )
            classes = model.classes_
            routed_set = route_with_threshold(classes, model.predict_proba(X), threshold)
            routed_eval = route_with_threshold(classes, model.predict_proba(X135[eval_half]), threshold)
            others = test & (y != CORPUS)
            deviated_135 += int((routed_eval != CORPUS).sum())
            deviated_test.append(int((routed_set[(test | hard) & (y == CORPUS)] != CORPUS).sum()))
            accuracy.append(float((routed_set[others] == y[others]).mean()))

        results[str(threshold)] = {
            "desvios_135": deviated_135,
            "desvios_corpus_test_y_dificiles_promedio": round(float(np.mean(deviated_test)), 1),
            "acierto_otras_rutas_test_promedio": round(float(np.mean(accuracy)), 4),
        }

    return {"params": {"C": c, "mitades": 2}, "por_umbral": results}


def log_arm(name: str, arm: dict, embedding_model: str) -> None:

    params = {"brazo": name, "embedder": embedding_model, "modelo_generacion": "ninguno", **{
        k: v for k, v in arm["params"].items() if not isinstance(v, dict)
    }}

    with tracked_run(STAGE, f"{EXP}-{name}", params):
        metrics = {k: v for k, v in arm["metricas"].items() if isinstance(v, (int, float))}
        log_metrics(metrics)


def main() -> dict:

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "summary.json"

    if summary_path.exists():
        raise SystemExit(f"{summary_path} ya existe; cambiar EXP para no sobrescribir resultados.")

    df = pd.read_csv(ROUTER_SET, dtype=str)
    y = df["ruta"].to_numpy()
    train = (df["split"] == "train").to_numpy()
    hard = (df["dificil"] == "1").to_numpy()
    test = (df["split"] == "test").to_numpy() & ~hard
    q135 = [q["question"] for q in load_questions()]

    embedder = get_embedder()
    X = encode(embedder, df["pregunta"].tolist())
    X135 = encode(embedder, q135)

    tfidf = run_tfidf(df, y, train, test, hard, q135)
    reference = tfidf["metricas"]["acierto_test"]
    lr_arm, lr_model, lr_threshold = run_embedding_arm("lr", make_lr, LR_C_GRID, X, y, X135, train, test, hard)
    knn_arm, _, _ = run_embedding_arm("knn", make_knn, KNN_K_GRID, X, y, X135, train, test, hard)

    for arm in (lr_arm, knn_arm):
        arm["decision"] = decision(arm, reference)

    summary = {
        "exp": EXP,
        "embedder": settings.embedding_model,
        "n": {
            "train": int(train.sum()),
            "test": int(test.sum()),
            "dificiles": int(hard.sum()),
            "preguntas_contenido": len(q135),
        },
        "referencia_tfidf": tfidf,
        "embeddings_lr": lr_arm,
        "embeddings_knn": knn_arm,
        "variante_fuera_de_protocolo_mitad_135_en_train": run_real_corpus_variant(
            X, y, X135, train, test, hard, lr_arm["params"]["hiperparametro"]
        ),
    }

    exported = RouteClassifier(
        classes=[str(c) for c in lr_model.classes_],
        coef=lr_model.coef_,
        intercept=lr_model.intercept_,
        min_confidence=lr_threshold,
        embedding_model=settings.embedding_model,
    )
    exported_probs = np.vstack([exported.probabilities(v) for v in X])

    if not np.allclose(exported_probs, lr_model.predict_proba(X), atol=1e-4):
        raise SystemExit("las probabilidades exportadas no coinciden con scikit-learn")

    exported.save(RESULTS_DIR / "router.npz")

    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    for name, arm in (("tfidf", tfidf), ("embeddings_lr", lr_arm), ("embeddings_knn", knn_arm)):
        log_arm(name, arm, settings.embedding_model)

    return summary


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=1, default=str))

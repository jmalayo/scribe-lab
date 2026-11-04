import re

import pandas as pd

from shared.eval.data import load_questions
from tests.unit.test_pipeline import REPO_ROOT

ROUTER_DIR = REPO_ROOT / "shared/eval/router"


def test_the_135_split_covers_every_question_and_keeps_groups_whole():

    split = pd.read_csv(ROUTER_DIR / "division_135_por_grupo.csv", dtype=str)

    assert sorted(split["id"]) == sorted(q["id"] for q in load_questions())
    assert set(split["split"]) == {"train", "test"}
    assert split.groupby("grupo")["split"].nunique().max() == 1


def test_realistic_anchors_appear_literally_in_their_document():

    df = pd.read_csv(ROUTER_DIR / "preguntas_corpus_realistas.csv", dtype=str)
    flat = lambda text: re.sub(r"\s+", " ", text)  # noqa: E731
    docs = {p.name: flat(p.read_text(encoding="utf-8")) for p in (REPO_ROOT / "corpus_demo/music-tagger").glob("*.md")}

    assert set(df["ruta"]) == {"corpus"}
    assert [r.id for r in df.itertuples() if flat(r.ancla_literal) not in docs[r.documento]] == []
    assert df.groupby("grupo")["split_sugerido"].nunique().max() == 1

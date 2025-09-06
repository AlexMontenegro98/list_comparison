# -*- coding: utf-8 -*-
"""
App Streamlit: Relações biunívocas (1-para-1) entre duas listas de nomes com lógica fuzzy.
"""

import io
import unicodedata
from typing import List, Tuple
import streamlit as st
import pandas as pd

try:
    from rapidfuzz import fuzz
    _HAS_RAPIDFUZZ = True
except Exception:
    _HAS_RAPIDFUZZ = False
    import difflib

try:
    from scipy.optimize import linear_sum_assignment
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

def strip_accents(text: str) -> str:
    text = unicodedata.normalize('NFD', text)
    return ''.join(ch for ch in text if unicodedata.category(ch) != 'Mn')

def normalize_name(s: str, lower: bool = True, remove_accents: bool = True) -> str:
    s = s.strip()
    if lower:
        s = s.lower()
    if remove_accents:
        s = strip_accents(s)
    return ' '.join(s.split())

def parse_names(block: str) -> List[str]:
    return [ln.strip() for ln in block.splitlines() if ln.strip()]

SIM_FUNCS = {
    "token_set_ratio": lambda a, b: fuzz.token_set_ratio(a, b) if _HAS_RAPIDFUZZ else int(100 * difflib.SequenceMatcher(None, a, b).ratio()),
    "token_sort_ratio": lambda a, b: fuzz.token_sort_ratio(a, b) if _HAS_RAPIDFUZZ else int(100 * difflib.SequenceMatcher(None, ' '.join(sorted(a.split())), ' '.join(sorted(b.split()))).ratio()),
    "WRatio": lambda a, b: fuzz.WRatio(a, b) if _HAS_RAPIDFUZZ else int(100 * difflib.SequenceMatcher(None, a, b).ratio()),
    "partial_ratio": lambda a, b: fuzz.partial_ratio(a, b) if _HAS_RAPIDFUZZ else int(100 * difflib.SequenceMatcher(None, a, b).ratio()),
}

def similarity_matrix(A: List[str], B: List[str], metric_key: str) -> List[List[int]]:
    sim = []
    f = SIM_FUNCS[metric_key]
    for a in A:
        row = [int(f(a, b)) for b in B]
        sim.append(row)
    return sim

def pad_to_square(matrix: List[List[int]], pad_value: int = 0) -> Tuple[List[List[int]], int, int]:
    m = len(matrix)
    n = len(matrix[0]) if m > 0 else 0
    size = max(m, n)
    sq = [row + [pad_value] * (size - n) for row in matrix]
    for _ in range(size - m):
        sq.append([pad_value] * size)
    return sq, m, n

def hungarian_assign(sim_matrix: List[List[int]]) -> List[Tuple[int, int]]:
    if not _HAS_SCIPY:
        return greedy_assign(sim_matrix)
    import numpy as np
    mat, m, n = pad_to_square(sim_matrix, pad_value=0)
    sq = np.array(mat, dtype=float)
    cost = 100.0 - sq
    r_idx, c_idx = linear_sum_assignment(cost)
    return [(int(r), int(c)) for r, c in zip(r_idx, c_idx) if r < m and c < n]

def greedy_assign(sim_matrix: List[List[int]]) -> List[Tuple[int, int]]:
    used_r, used_c, pairs = set(), set(), []
    m, n = len(sim_matrix), len(sim_matrix[0]) if sim_matrix else 0
    all_scores = [(sim_matrix[i][j], i, j) for i in range(m) for j in range(n)]
    all_scores.sort(reverse=True)
    for s, i, j in all_scores:
        if i not in used_r and j not in used_c:
            used_r.add(i)
            used_c.add(j)
            pairs.append((i, j))
    return pairs

st.set_page_config(page_title="Relações Biunívocas Fuzzy", page_icon="🧩", layout="wide")
st.title("🧩 Relações biunívocas entre listas com lógica fuzzy")

with st.sidebar:
    st.header("Configurações")
    metric = st.selectbox("Métrica de similaridade", list(SIM_FUNCS.keys()))
    lower = st.checkbox("Ignorar maiúsculas/minúsculas", True)
    rm_accents = st.checkbox("Remover acentos", True)
    threshold = st.slider("Limite mínimo (0–100)", 0, 100, 70)
    hide_100 = st.checkbox("Ocultar casos com similaridade 100", value=False)

col1, col2 = st.columns(2)
with col1:
    a_text = st.text_area("Lista A (um nome por linha)", height=220)
with col2:
    b_text = st.text_area("Lista B (um nome por linha)", height=220)

if st.button("🔗 Calcular"):
    A_raw, B_raw = parse_names(a_text), parse_names(b_text)
    if not A_raw or not B_raw:
        st.error("Forneça pelo menos um nome em cada lista.")
        st.stop()
    A_norm = [normalize_name(x, lower, rm_accents) for x in A_raw]
    B_norm = [normalize_name(x, lower, rm_accents) for x in B_raw]
    sim = similarity_matrix(A_norm, B_norm, metric)
    pairs = hungarian_assign(sim)
    rows = []
    matched_A, matched_B = set(), set()
    for i, j in pairs:
        matched_A.add(i)
        matched_B.add(j)
        score = sim[i][j]
        if score >= threshold:
            rows.append({"A": A_raw[i], "B": B_raw[j], "Similaridade": score})
        else:
            rows.append({"A": A_raw[i], "B": "Sem correspondência", "Similaridade": score})
    # Adiciona casos sem correspondência em uma lista ou outra
    for i in range(len(A_raw)):
        if i not in matched_A:
            rows.append({"A": A_raw[i], "B": "Sem correspondência", "Similaridade": 0})
    for j in range(len(B_raw)):
        if j not in matched_B:
            rows.append({"A": "Sem correspondência", "B": B_raw[j], "Similaridade": 0})
    df = pd.DataFrame(rows)
    if hide_100:
        df = df[df["Similaridade"] < 100]
    st.dataframe(df, use_container_width=True, hide_index=True)
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("💾 Baixar CSV", csv_bytes, "pareamento_fuzzy.csv", "text/csv")
    xlsx_bytes = io.BytesIO()
    with pd.ExcelWriter(xlsx_bytes, engine="xlsxwriter") as writer:
        df.to_excel(writer, index=False)
    st.download_button("📊 Baixar XLSX", xlsx_bytes.getvalue(), "pareamento_fuzzy.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

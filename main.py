import streamlit as st
import pandas as pd
import graphviz
from collections import deque


st.set_page_config(page_title="Эквивалентность автоматов Мили", layout="wide")
st.title("Проверка эквивалентности автоматов Мили")
st.caption("Метод автомата произведения (теорема Мура)")


# ═══════════════════════════════════════════════════════════
#  Sidebar – parameters
# ═══════════════════════════════════════════════════════════

st.sidebar.header("Параметры")

alphabet_raw = st.sidebar.text_input("Входной алфавит (через запятую)", "a, b")
alphabet = [tok.strip() for tok in alphabet_raw.split(",") if tok.strip()]

st.sidebar.subheader("Автомат A")
sa_raw = st.sidebar.text_input("Состояния A (через запятую)", "q0, q1, q2")
states_a = [tok.strip() for tok in sa_raw.split(",") if tok.strip()]
init_a = st.sidebar.selectbox("Начальное состояние A", states_a)

st.sidebar.subheader("Автомат B")
sb_raw = st.sidebar.text_input("Состояния B (через запятую)", "s0, s1")
states_b = [tok.strip() for tok in sb_raw.split(",") if tok.strip()]
init_b = st.sidebar.selectbox("Начальное состояние B", states_b)

DASH = "-"


# ═══════════════════════════════════════════════════════════
#  Core functions
# ═══════════════════════════════════════════════════════════

def create_automaton_from_table(df, alphabet):
    """Return (delta, lam) dicts parsed from an edited DataFrame.
    Transitions marked with '-' are omitted (partial automaton)."""
    delta, lam = {}, {}
    for _, row in df.iterrows():
        q = row["Состояние"]
        for x in alphabet:
            d_val = str(row[f"δ({x})"]).strip()
            l_val = str(row[f"λ({x})"]).strip()
            if d_val == DASH or l_val == DASH:
                continue
            delta[(q, x)] = d_val
            lam[(q, x)] = l_val
    return delta, lam


def draw_automaton_graph(name, states, alphabet, delta, lam, init_state):
    """Graphviz Digraph for a single Mealy automaton."""
    g = graphviz.Digraph(name)
    g.attr(rankdir="LR")

    g.node(f"_ini_{name}", shape="none", width="0", height="0", label="")
    g.edge(f"_ini_{name}", init_state)

    for s in states:
        g.node(s, shape="circle")

    edges = {}
    for s in states:
        for x in alphabet:
            ns = delta.get((s, x))
            if ns and ns != DASH:
                edges.setdefault((s, ns), []).append(f"{x}/{lam[(s, x)]}")

    for (src, dst), lbls in edges.items():
        g.edge(src, dst, label="  " + "\n".join(lbls) + "  ")
    return g


def build_product_automaton(sa, sb, alph, da, la, db, lb):
    """Build product states, delta_prod, lam_prod."""
    prod = [(qa, qb) for qa in sa for qb in sb]
    dp, lp = {}, {}
    for qa, qb in prod:
        for x in alph:
            na = da.get((qa, x))
            nb = db.get((qb, x))
            if na and nb:
                dp[((qa, qb), x)] = (na, nb)
                lp[((qa, qb), x)] = (la[(qa, x)], lb[(qb, x)])
    return prod, dp, lp


def build_product_table(prod, alph, dp, lp):
    """Display DataFrame for product automaton table."""
    rows = []
    for qa, qb in prod:
        row = {"Состояние": f"({qa},{qb})"}
        for x in alph:
            k = ((qa, qb), x)
            if k in dp:
                ns, out = dp[k], lp[k]
                row[x] = f"({ns[0]},{ns[1]})  ({out[0]},{out[1]})"
            else:
                row[x] = "—"
        rows.append(row)
    return pd.DataFrame(rows)


def compute_reachable_states(init_pair, alph, dp):
    """BFS from init_pair; return set of reachable (qa, qb) tuples."""
    visited = {init_pair}
    queue = deque([init_pair])
    while queue:
        cur = queue.popleft()
        for x in alph:
            k = (cur, x)
            if k in dp:
                nxt = dp[k]
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
    return visited


def draw_product_graph(name, states_list, alph, dp, lp, init_pair=None, mismatches=None):
    """Graphviz Digraph for a product automaton (subset of states)."""
    g = graphviz.Digraph(name)
    g.attr(rankdir="LR")
    states_set = set(states_list)

    if init_pair and init_pair in states_set:
        il = f"({init_pair[0]},{init_pair[1]})"
        g.node("_i_", shape="none", width="0", height="0", label="")
        g.edge("_i_", il)

    for qa, qb in states_list:
        g.node(f"({qa},{qb})", shape="circle")

    mm_set = set()
    if mismatches:
        for st_, x, _, _ in mismatches:
            mm_set.add((st_, x))

    for qa, qb in states_list:
        for x in alph:
            k = ((qa, qb), x)
            if k in dp:
                ns = dp[k]
                if ns not in states_set:
                    continue
                out = lp[k]
                src = f"({qa},{qb})"
                dst = f"({ns[0]},{ns[1]})"
                lbl = f"{x}/({out[0]},{out[1]})"
                clr = "red" if ((qa, qb), x) in mm_set else "black"
                g.edge(src, dst, label="  " + lbl + "  ", color=clr, fontcolor=clr)
    return g


def check_moore_equivalence(reachable, alph, dp, lp):
    """Return (is_equiv, mismatches)."""
    bad = []
    for st_ in reachable:
        for x in alph:
            k = (st_, x)
            if k in lp:
                oa, ob = lp[k]
                if str(oa) != str(ob):
                    bad.append((st_, x, oa, ob))
    return len(bad) == 0, bad


# ═══════════════════════════════════════════════════════════
#  Step 1 – Transition tables
# ═══════════════════════════════════════════════════════════

st.header("Этап 1. Таблицы переходов")


def _default_table(states, alph):
    rows = []
    for s in states:
        row = {"Состояние": s}
        for x in alph:
            row[f"δ({x})"] = DASH
            row[f"λ({x})"] = DASH
        rows.append(row)
    return pd.DataFrame(rows)


col1, col2 = st.columns(2)

key_a = f"edA_{'|'.join(states_a)}_{'|'.join(alphabet)}"
key_b = f"edB_{'|'.join(states_b)}_{'|'.join(alphabet)}"

with col1:
    st.subheader("Автомат A")
    ccfg_a = {"Состояние": st.column_config.TextColumn(disabled=True)}
    for x in alphabet:
        ccfg_a[f"δ({x})"] = st.column_config.SelectboxColumn(
            options=[DASH] + states_a, required=True
        )
    ed_a = st.data_editor(
        _default_table(states_a, alphabet),
        column_config=ccfg_a,
        key=key_a,
        hide_index=True,
    )

with col2:
    st.subheader("Автомат B")
    ccfg_b = {"Состояние": st.column_config.TextColumn(disabled=True)}
    for x in alphabet:
        ccfg_b[f"δ({x})"] = st.column_config.SelectboxColumn(
            options=[DASH] + states_b, required=True
        )
    ed_b = st.data_editor(
        _default_table(states_b, alphabet),
        column_config=ccfg_b,
        key=key_b,
        hide_index=True,
    )

delta_a, lam_a = create_automaton_from_table(ed_a, alphabet)
delta_b, lam_b = create_automaton_from_table(ed_b, alphabet)


# ═══════════════════════════════════════════════════════════
#  Step 2 – Automaton graphs
# ═══════════════════════════════════════════════════════════

st.header("Этап 2. Графы автоматов")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Автомат A")
    st.graphviz_chart(
        draw_automaton_graph("A", states_a, alphabet, delta_a, lam_a, init_a)
    )
with col2:
    st.subheader("Автомат B")
    st.graphviz_chart(
        draw_automaton_graph("B", states_b, alphabet, delta_b, lam_b, init_b)
    )


# ═══════════════════════════════════════════════════════════
#  Step 3 – Cartesian product
# ═══════════════════════════════════════════════════════════

st.header("Этап 3. Декартово произведение состояний")

prod_states, dp, lp = build_product_automaton(
    states_a, states_b, alphabet, delta_a, lam_a, delta_b, lam_b
)

st.latex(
    r"Q \times S = \{"
    + r",\ ".join(f"({qa},{qb})" for qa, qb in prod_states)
    + r"\}"
)


# ═══════════════════════════════════════════════════════════
#  Step 4 – Product table
# ═══════════════════════════════════════════════════════════

st.header("Этап 4. Таблица автомата произведения")
st.dataframe(
    build_product_table(prod_states, alphabet, dp, lp),
    hide_index=True,
    use_container_width=True,
)


# ═══════════════════════════════════════════════════════════
#  Step 5 – Full product graph
# ═══════════════════════════════════════════════════════════

st.header("Этап 5. Граф автомата произведения")

init_pair = (init_a, init_b)
st.graphviz_chart(
    draw_product_graph("prod_full", prod_states, alphabet, dp, lp, init_pair)
)


# ═══════════════════════════════════════════════════════════
#  Step 6 – Reachable states
# ═══════════════════════════════════════════════════════════

st.header("Этап 6. Удаление недостижимых состояний")

reachable = compute_reachable_states(init_pair, alphabet, dp)
reach_list = [p for p in prod_states if p in reachable]

st.write(
    "**Достижимые состояния:**  { "
    + ",  ".join(f"({qa},{qb})" for qa, qb in reach_list)
    + " }"
)

removed = [p for p in prod_states if p not in reachable]
if removed:
    st.write(
        "**Удалены (недостижимые):**  { "
        + ",  ".join(f"({qa},{qb})" for qa, qb in removed)
        + " }"
    )
else:
    st.write("Все состояния достижимы — удалять нечего.")

equiv, mismatches = check_moore_equivalence(reachable, alphabet, dp, lp)

st.subheader("Граф достижимой части автомата произведения")
st.graphviz_chart(
    draw_product_graph("reach", reach_list, alphabet, dp, lp, init_pair, mismatches)
)


# ═══════════════════════════════════════════════════════════
#  Step 7 – Equivalence verdict
# ═══════════════════════════════════════════════════════════

st.header("Этап 7. Результат проверки эквивалентности")

if equiv:
    st.success("Автоматы A и B **эквивалентны**.")
    st.info(
        "На всех переходах достижимой части автомата произведения "
        "выходные сигналы совпадают: λ_A(q,x) = λ_B(s,x)."
    )
else:
    st.error("Автоматы A и B **НЕ эквивалентны**.")
    st.write("Переходы с различающимися выходами:")
    for (qa, qb), x, oa, ob in mismatches:
        st.write(
            f"- Состояние **({qa},{qb})**, вход **{x}** → "
            f"выход A = **{oa}**, выход B = **{ob}**"
        )

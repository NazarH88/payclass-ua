"""Звіт для розділу 3: статистика, таблиці (CSV + Markdown) і рисунки (PNG, 300 dpi).

Нових запитів до API немає — усе з уже збережених результатів і кешу.

Запуск (після experiments.collect_preds):
    .venv/bin/python -m experiments.report
    → experiments/results/figures/*.png, experiments/results/tables/*.csv, experiments/results/tables.md
"""
from __future__ import annotations

import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402
from statsmodels.stats.contingency_tables import mcnemar  # noqa: E402

from core.config import ROOT, category_names  # noqa: E402
from experiments.evaluate import expected_calibration_error  # noqa: E402

RES = ROOT / "experiments" / "results"
FIG = RES / "figures"
TAB = RES / "tables"
PREDS = RES / "preds"
CATS = category_names()
SEED, N_BOOT = 42, 2000

METHODS = {  # ключ у all_<split>.csv → (назва для роботи, група)
    "rules": ("Правила (рівень 1)", "Без LLM"),
    "tfidf": ("TF-IDF + LogReg", "Без LLM"),
    "emb": ("Ембединги + MCC + LogReg (рівень 2)", "Без LLM"),
    "zs_nano": ("LLM zero-shot (nano)", "LLM для кожної транзакції"),
    "zs_mini": ("LLM zero-shot (mini)", "LLM для кожної транзакції"),
    "fs_nano": ("LLM few-shot (nano)", "LLM для кожної транзакції"),
    "rag3_nano": ("LLM + RAG, k=3 (nano)", "LLM для кожної транзакції"),
    "rag5_nano": ("LLM + RAG, k=5 (nano)", "LLM для кожної транзакції"),
    "cascade": ("Каскад (запропонований)", "Каскад"),
}
GROUP_COLORS = {"Без LLM": "#94A3B8", "LLM для кожної транзакції": "#8B5CF6", "Каскад": "#DB2777"}
LEVEL_COLORS = ["#10B981", "#3B82F6", "#8B5CF6", "#F59E0B"]
LEVEL_NAMES = ["1 · правила", "2 · ембединги", "3 · LLM + RAG", "4 · експерт"]


# ---------------- оформлення ----------------

def ua(x: float, digits: int = 3) -> str:
    """Число з десятковою комою (як прийнято в українських текстах)."""
    return f"{x:.{digits}f}".replace(".", ",")


def ua_pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}".replace(".", ",") + " %"


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    font = "Times New Roman" if any("Times New Roman" in f.name for f in matplotlib.font_manager.fontManager.ttflist) \
        else "DejaVu Serif"
    plt.rcParams.update({"font.family": font, "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
                         "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
                         "axes.spines.top": False, "axes.spines.right": False})


COMMA = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))
PCT = FuncFormatter(lambda x, _: f"{x * 100:g}".replace(".", ",") + " %")


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("  рисунок:", name)


def latest(pattern: str) -> str:
    return sorted(glob.glob(str(RES / pattern)))[-1]


# ---------------- статистика ----------------

def macro_f1(y, p) -> float:
    return f1_score(y, p, labels=CATS, average="macro", zero_division=0)


def bootstrap(df: pd.DataFrame, cols: list[str]) -> dict[str, np.ndarray]:
    """Бутстреп macro-F1: 2000 вибірок з поверненням; однакові індекси для всіх методів (парність)."""
    rng = np.random.default_rng(SEED)
    y = df["gold"].to_numpy()
    preds = {c: df[f"{c}_pred"].to_numpy() for c in cols}
    out = {c: np.empty(N_BOOT) for c in cols}
    for b in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        for c in cols:
            out[c][b] = macro_f1(y[idx], preds[c][idx])
    return out


def mcnemar_row(y, a, b) -> dict:
    ca, cb = a == y, b == y
    table = [[int((ca & cb).sum()), int((ca & ~cb).sum())], [int((~ca & cb).sum()), int((~ca & ~cb).sum())]]
    return {"лише_каскад_правий": table[0][1], "лише_інший_правий": table[1][0],
            "p": float(mcnemar(table, exact=True).pvalue)}


# ---------------- головна логіка ----------------

# ---------------- схема каскаду ----------------

def draw_cascade_scheme(shares: list[float], tau2: float, tau3: float, k: int, n_test: int) -> None:
    """Рис. 0 — схема каскаду. Малюється кодом (matplotlib); частки й пороги беруться з результатів E5."""
    fig, ax = plt.subplots(figsize=(10, 9.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(17, 118)
    ax.axis("off")
    ink = "#1E293B"

    def box(cx, cy, w, h, title, sub="", color="#64748B", alpha=.12, ls="-"):
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                    facecolor=color, alpha=alpha, edgecolor="none"))
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                    facecolor="none", edgecolor=color, lw=1.6, linestyle=ls))
        if sub:
            ax.text(cx, cy + 1.9, title, ha="center", va="center", fontsize=12, fontweight="bold", color=ink)
            ax.text(cx, cy - 2.1, sub, ha="center", va="center", fontsize=10.5, color=ink, linespacing=1.25)
        else:
            ax.text(cx, cy, title, ha="center", va="center", fontsize=11.5, color=ink, linespacing=1.3)

    def arrow(x1, y1, x2, y2, label="", dx=1.2, dy=0, ls="-", ha="left"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.3, linestyle=ls, mutation_scale=14))
        if label:
            ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, label, fontsize=10.5, color=ink, ha=ha, va="center",
                    style="italic")

    X, W, H = 46, 38, 10          # центральна колонка рівнів
    XO, WO = 88, 20               # колонка результатів
    XS, WS = 12, 20               # ліва колонка: допоміжні компоненти
    ys = [94, 74, 52, 32]
    lv_col = LEVEL_COLORS

    box(X, 112, W + 22, 9, "Виписка (CSV / XLSX)  →  імпорт у єдину схему\n→  знеособлення персональних даних",
        color="#64748B", alpha=.08)
    arrow(X, 107.1, X, ys[0] + H / 2 + 0.6)

    titles = ["Рівень 1. Правила", "Рівень 2. Ембединги + MCC", f"Рівень 3. LLM + RAG (k = {k})", "Рівень 4. Експерт"]
    subs = ["ключові слова + таблиця MCC", "ембединг опису + MCC → LogReg",
            "gpt-5.4-nano, відповідь у JSON", "черга перевірки в інтерфейсі"]
    accept = ["правило\nспрацювало", f"p ≥ τ2 = {ua(tau2, 1)}", f"p ≥ τ3 = {ua(tau3, 2)}", "рішення\nексперта"]
    for i, (y, t, sb, acc, sh) in enumerate(zip(ys, titles, subs, accept, shares)):
        box(X, y, W, H, t, sb, color=lv_col[i], alpha=.16)
        box(XO, y, WO, H - 1, f"категорія, рівень {i + 1}\n{ua_pct(sh)} транзакцій", color=lv_col[i], alpha=.07)
        arrow(X + W / 2 + 0.6, y, XO - WO / 2 - 0.6, y, acc, dx=0, dy=4.4 if "\n" in acc else 3.0, ha="center")
        if i < 3:
            arrow(X, y - H / 2 - 0.6, X, ys[i + 1] + H / 2 + 0.6, "ні", dx=1.2, dy=2.2 if i == 1 else 0)

    # База прикладів RAG і зворотний зв'язок від експерта
    box(XS, 42, WS, 9, "База прикладів\n(train + виправлення)", color="#8B5CF6", alpha=.07)
    arrow(XS + WS / 2 + 0.6, 45, X - W / 2 - 0.6, ys[2] - 2)
    ax.text(XS, 50.5, "3 найближчі приклади", ha="center", fontsize=10.5, color=ink, style="italic")
    arrow(X - W / 2 - 0.6, ys[3] + 1, XS + WS / 2 + 0.6, 39)
    ax.text(XS, 33.8, "виправлення", ha="center", fontsize=10.5, color=ink, style="italic")

    # Опційна перевірка узгодженості MCC з описом (E8b)
    box(XS, 84, WS, 9, "Перевірка MCC\nза описом (опційно)", color="#64748B", alpha=.05, ls="--")
    arrow(XS + WS / 2 + 0.6, 86.5, X - W / 2 - 0.6, ys[0] - 1.5, ls="--")
    arrow(XS + WS / 2 + 0.6, 81.5, X - W / 2 - 0.6, ys[1] + 1.5, ls="--")

    # Поділ на локальні рівні та звернення до API
    ax.plot([2, 98], [62.6, 62.6], color="#94A3B8", lw=1, ls=":")
    ax.text(98, 63.8, "локально, без LLM", ha="right", fontsize=10, color="#475569")
    ax.text(98, 61.4, "звернення до LLM: " + ua_pct(shares[2] + shares[3]), ha="right", va="top", fontsize=10,
            color="#475569")
    ax.text(50, 21, f"Частки — тестова вибірка (n = {n_test}); пороги τ2, τ3 обрано на валідаційній вибірці.\n"
                    "Перед кожним запитом до API описи знеособлюються.", ha="center", va="center", fontsize=10,
            color="#475569", linespacing=1.4)
    save(fig, "fig00_cascade_scheme")


def main() -> None:
    setup_style()
    TAB.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(PREDS / "all_test.csv")
    val = pd.read_csv(PREDS / "all_val.csv")
    e24 = pd.read_csv(latest("e2_e4_2*.csv"))
    e5 = json.load(open(latest("e5_2*.json"), encoding="utf-8"))
    e1 = json.load(open(latest("e1_2*.json"), encoding="utf-8"))
    md: list[str] = ["# Таблиці для розділу 3 (згенеровано experiments/report.py)\n"]

    # ===== Таблиця 1: набір даних =====
    splits = {s: pd.read_csv(ROOT / "data" / "labeled" / f"{s}.csv") for s in ("train", "val", "test")}
    t1 = pd.DataFrame({s: d["label"].value_counts() for s, d in splits.items()}).reindex(CATS).fillna(0).astype(int)
    t1["Усього"] = t1.sum(axis=1)
    t1.loc["Усього"] = t1.sum()
    t1.index.name = "Категорія"
    t1.to_csv(TAB / "t1_dataset.csv")
    md += ["## Таблиця 1. Розподіл транзакцій за категоріями та частинами вибірки\n",
           t1.rename(columns={"train": "Навчальна", "val": "Валідаційна", "test": "Тестова"}).to_markdown(), "\n"]

    # ===== Бутстреп і головна таблиця =====
    cols = list(METHODS)
    boot = bootstrap(test, cols)
    cost = {r.config: r for r in e24[e24.split == "test"].itertuples()}
    rows = []
    for c in cols:
        name, group = METHODS[c]
        y, p = test["gold"], test[f"{c}_pred"]
        conf = test.get(f"{c}_conf")
        lo, hi = np.percentile(boot[c], [2.5, 97.5])
        if c == "cascade":
            llm, usd = e5["test"]["cascade"]["llm_share"], e5["test"]["cost_per_1000_usd"]["cascade"]
            # затримка LLM лише для транзакцій, що дійшли до рівнів 3–4
            l3 = pd.read_csv(PREDS / "rag3_nano_test.csv").set_index("tx_id").loc[
                test.loc[test["cascade_level"] >= 3, "tx_id"], "latency_ms"]
            lat = f"{l3.mean():.0f} / {np.percentile(l3, 95):.0f} (лише {ua_pct(llm)} тр.)"
        elif c in cost:
            llm, usd = 1.0, cost[c].cost_per_1000_usd
            l = pd.read_csv(PREDS / f"{c}_test.csv")["latency_ms"].dropna()  # з кешу — затримка першого запиту
            lat = f"{l.mean():.0f} / {np.percentile(l, 95):.0f}"
        else:
            llm, usd, lat = 0.0, 0.0, "—"
        rows.append({"key": c, "Метод": name, "Група": group, "macro_f1": macro_f1(y, p), "ci_lo": lo, "ci_hi": hi,
                     "accuracy": accuracy_score(y, p),
                     "ece": expected_calibration_error(y, p, conf) if conf is not None and c != "rules" else np.nan,
                     "llm_share": llm, "usd_1000": usd, "latency": lat})
    t2 = pd.DataFrame(rows)
    t2.to_csv(TAB / "t2_main_results.csv", index=False)
    t2_md = pd.DataFrame({
        "Метод": t2["Метод"],
        "macro-F1 [95 % ДІ]": [f"{ua(r.macro_f1)} [{ua(r.ci_lo)}; {ua(r.ci_hi)}]" for r in t2.itertuples()],
        "Accuracy": t2["accuracy"].map(ua),
        "ECE": t2["ece"].map(lambda v: "—" if pd.isna(v) else ua(v)),
        "Звернень до LLM": t2["llm_share"].map(ua_pct),
        "Затримка LLM, мс (сер. / p95)": t2["latency"].fillna("—"),
        "Вартість 1000 тр., $": t2["usd_1000"].map(lambda v: ua(v, 4)),
    })
    md += ["## Таблиця 2. Порівняння методів на тестовій вибірці (n = 269)\n",
           "95 % довірчі інтервали — бутстреп (2000 вибірок). ECE для правил не визначено (впевненість = 1).\n",
           t2_md.to_markdown(index=False), "\n"]

    # ===== Таблиця 3: Мак-Немар і парна різниця =====
    y = test["gold"].to_numpy()
    rows = []
    for c in [k for k in cols if k != "cascade"]:
        m = mcnemar_row(y, test["cascade_pred"].to_numpy(), test[f"{c}_pred"].to_numpy())
        diff = boot["cascade"] - boot[c]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append({"Порівняння": f"Каскад vs {METHODS[c][0]}", **m,
                     "різниця_macro_f1": macro_f1(y, test["cascade_pred"]) - macro_f1(y, test[f"{c}_pred"]),
                     "diff_lo": lo, "diff_hi": hi})
    t3 = pd.DataFrame(rows)
    t3.to_csv(TAB / "t3_mcnemar.csv", index=False)
    md += ["## Таблиця 3. Тест Мак-Немара (точний) і парна бутстреп-різниця macro-F1 (каскад − метод)\n",
           pd.DataFrame({
               "Порівняння": t3["Порівняння"],
               "Лише каскад правий": t3["лише_каскад_правий"], "Лише інший правий": t3["лише_інший_правий"],
               "p-значення": t3["p"].map(lambda v: "< 0,001" if v < 0.001 else ua(v)),
               "Значуща (α = 0,05)": t3["p"].map(lambda v: "так" if v < 0.05 else "ні"),
               "Δ macro-F1 [95 % ДІ]": [f"{ua(r.різниця_macro_f1, 3)} [{ua(r.diff_lo)}; {ua(r.diff_hi)}]"
                                        for r in t3.itertuples()],
           }).to_markdown(index=False), "\n"]

    # ===== Таблиця 4: F1 за класами =====
    sel = ["rules", "tfidf", "emb", "zs_nano", "rag3_nano", "cascade"]
    t4 = pd.DataFrame({METHODS[c][0]: f1_score(test["gold"], test[f"{c}_pred"], labels=CATS, average=None,
                                                zero_division=0) for c in sel}, index=CATS)
    t4["Підтримка (test)"] = test["gold"].value_counts().reindex(CATS).fillna(0).astype(int)
    t4.index.name = "Категорія"
    t4.to_csv(TAB / "t4_per_class_f1.csv")
    md += ["## Таблиця 4. F1 за категоріями на тестовій вибірці\n",
           t4.apply(lambda col: col.map(ua) if col.name != "Підтримка (test)" else col).to_markdown(), "\n"]

    # ===== Таблиця 5: рівні каскаду =====
    sel5 = e5["selection"]
    lv = {s: d["cascade_level"].value_counts(normalize=True).reindex([1, 2, 3, 4]).fillna(0) for s, d in
          (("val", val), ("test", test))}
    t5 = pd.DataFrame({"Валідаційна": lv["val"], "Тестова": lv["test"]})
    t5.index = LEVEL_NAMES
    t5.to_csv(TAB / "t5_levels.csv")
    tc = e5["test"]["cascade"]
    md += [f"## Таблиця 5. Частка транзакцій, закритих кожним рівнем каскаду (τ2 = {ua(sel5['tau2'], 2)}, "
           f"τ3 = {ua(sel5['tau3'], 2)}, обрано на валідаційній вибірці)\n",
           t5.apply(lambda c: c.map(ua_pct)).to_markdown(), "\n",
           f"Точність автоматично прийнятих рішень (рівні 1–3) на test: {ua(tc['acc_auto'])}; "
           f"macro-F1 з урахуванням перевірки експертом: {ua(tc['macro_f1_with_expert'])}.\n"]

    # ===== Таблиця 6: абляції =====
    e6v1 = json.load(open(latest("e6_*val_n42_classify_v1_*.json"), encoding="utf-8"))
    e6v2 = json.load(open(latest("e6_*val_n42_classify_v2_*.json"), encoding="utf-8"))
    el = e1["embedding_logreg"]
    abl = [
        ("Промпт LLM (val, n = 42)", "v1: таксономія + правила", e6v1["macro_f1"], e6v1["cost_per_1000_usd"]),
        ("Промпт LLM (val, n = 42)", "v2: + MCC-підказки, правила для держпослуг і шуму", e6v2["macro_f1"],
         e6v2["cost_per_1000_usd"]),
        ("Рівень 2 (val)", "ембединг тексту з MCC у тексті", el["val_embedding_only"]["macro_f1"], None),
        ("Рівень 2 (val)", "ембединг опису + one-hot MCC, без калібрування", el["val_uncalibrated"]["macro_f1"], None),
        ("Рівень 2 (val)", "ембединг опису + one-hot MCC, sigmoid-калібрування", el["val"]["macro_f1"], None),
    ]
    for cfg, label in [("zs_nano", "zero-shot"), ("fs_nano", "few-shot (1 приклад на клас)"),
                       ("rag3_nano", "RAG, k = 3"), ("rag5_nano", "RAG, k = 5")]:
        r = e24[(e24.split == "val") & (e24.config == cfg)].iloc[0]
        abl.append(("Режим LLM (val)", label, r.macro_f1, r.cost_per_1000_usd))
    # Пошук прикладів для RAG: частка випадків, коли правильна мітка є серед k = 3 знайдених (val)
    from core.clf import tx_to_embed_text_plain
    from core.embed import embed_texts
    from core.retrieve import ExampleStore
    store = ExampleStore(splits["train"])
    Q, _ = embed_texts(tx_to_embed_text_plain(splits["val"]).tolist())
    for boost in (0.0, 0.1, 0.3):
        nn = store.nearest(Q, 3, splits["val"]["mcc"].tolist(), boost)
        hit = np.mean([any(e["label"] == y for e in n) for n, y in zip(nn, splits["val"]["label"])])
        abl.append(("Пошук прикладів RAG (val; частка з правильною міткою серед k = 3)",
                    f"бонус за однаковий MCC = {ua(boost, 1)}", hit, None))
    t6 = pd.DataFrame(abl, columns=["Експеримент", "Варіант", "macro_f1", "usd_1000"])
    t6.to_csv(TAB / "t6_ablations.csv", index=False)
    md += ["## Таблиця 6. Абляційні експерименти (усі рішення ухвалювались на валідаційній вибірці)\n",
           t6.assign(**{"macro-F1 / частка": t6["macro_f1"].map(ua),
                        "Вартість 1000 тр., $": t6["usd_1000"].map(lambda v: "—" if pd.isna(v) else ua(v, 4))})
           [["Експеримент", "Варіант", "macro-F1 / частка", "Вартість 1000 тр., $"]].to_markdown(index=False), "\n"]

    # ===== Таблиця 7: E6 (розмітка LLM) =====
    e6 = json.load(open(latest("e6_*data_all_classify_v2_*.json"), encoding="utf-8"))
    lab = pd.read_csv(glob.glob(str(ROOT / "data" / "labeled" / "llm_labels_*_data_all_classify_v2.csv"))[0])
    lab["ok"] = lab["gold"] == lab["category"]
    thr = [0.0, 0.6, 0.7, 0.8, 0.9]
    t7 = pd.DataFrame([{"Поріг впевненості": t, "Частка": (lab.confidence >= t).mean(),
                        "Accuracy": lab[lab.confidence >= t].ok.mean()} for t in thr])
    t7.to_csv(TAB / "t7_e6_labeling.csv", index=False)
    md += ["## Таблиця 7. E6: згода LLM-розмітки з еталонними мітками (усі 1282 транзакції)\n",
           f"macro-F1 = {ua(e6['macro_f1'])}, accuracy = {ua(e6['accuracy'])}, κ Коена = {ua(e6['cohen_kappa'])}, "
           f"валідний JSON = {ua_pct(e6['valid_json_share'])}, вартість = {ua(e6['cost_usd'], 3)} $.\n",
           t7.assign(**{"Поріг впевненості": t7["Поріг впевненості"].map(lambda v: "усі" if v == 0 else f"≥ {ua(v, 1)}"),
                        "Частка": t7["Частка"].map(ua_pct), "Accuracy": t7["Accuracy"].map(ua)}).to_markdown(index=False),
           "\n"]

    # ===== Таблиця 8: E7 =====
    rv = pd.read_csv(RES / "e7_review.csv")
    fields = {"counterparty_name": "Назва контрагента", "counterparty_type": "Тип контрагента",
              "document_ref": "Номер документа", "period": "Період", "vat": "ПДВ"}
    t8 = pd.DataFrame([{"Поле": n, "Заповнено": rv[f].notna().mean(), "Точність": rv[f"ok_{f}"].mean()}
                       for f, n in fields.items()])
    allok = rv[[f"ok_{f}" for f in fields]].min(axis=1).mean()
    t8.to_csv(TAB / "t8_e7_fields.csv", index=False)
    md += ["## Таблиця 8. E7: точність деталізації за полями (n = 120)\n",
           "Оцінювання — LLM-асистент за фіксованими критеріями (e7_criteria.md) з вибірковою перевіркою автором.\n",
           t8.assign(Заповнено=t8["Заповнено"].map(ua_pct), Точність=t8["Точність"].map(ua)).to_markdown(index=False),
           f"\nУсі п'ять полів правильні: {ua(allok)}.\n"]

    # ===== Таблиця 9: E8 — стійкість до шуму MCC =====
    e8 = pd.read_csv(latest("e8_mcc_noise_2*.csv"))
    kind_ua = {"clean": "без шуму", "missing": "MCC відсутній", "wrong": "MCC неправильний"}
    e8.to_csv(TAB / "t9_e8_mcc_noise.csv", index=False)
    md += ["## Таблиця 9. E8: стійкість до відсутніх і неправильних MCC (test, пороги з E5 без змін)\n",
           pd.DataFrame({
               "Шум": e8["kind"].map(kind_ua),
               "Частка тр.": e8["p"].map(lambda v: "—" if v == 0 else ua_pct(v, 0)),
               "macro-F1 каскаду": e8["cascade_macro_f1"].map(ua),
               "macro-F1 LLM-only": e8["llm_only_macro_f1"].map(ua),
               "Мак-Немар, p": e8["mcnemar_p"].map(lambda v: ua(v)),
               "До LLM": e8["llm_share"].map(ua_pct),
               "До експерта": e8["share_l4"].map(ua_pct),
               "Точність автоматичних": e8["acc_auto"].map(ua),
           }).to_markdown(index=False), "\n"]

    # ===== Таблиця 10: E8b — перевірка узгодженості MCC з описом =====
    e8b = pd.read_csv(latest("e8b_test_2*.csv"))
    e8b_cfg = json.load(open(latest("e8b_2*.json"), encoding="utf-8"))
    e8b.to_csv(TAB / "t10_e8b_mcc_gate.csv", index=False)
    md += [f"## Таблиця 10. E8b: каскад з перевіркою узгодженості MCC з описом (γ = {ua(e8b_cfg['gamma'], 1)}, "
           "рівні 1–2; обрано на зашумленій валідаційній вибірці), test\n",
           pd.DataFrame({
               "Шум": e8b["kind"].map(kind_ua),
               "Частка тр.": e8b["p"].map(lambda v: "—" if v == 0 else ua_pct(v, 0)),
               "macro-F1: базовий каскад": e8b["base_macro_f1"].map(ua),
               "macro-F1: з перевіркою": e8b["gated_macro_f1"].map(ua),
               "macro-F1: LLM-only": e8b["llm_only_macro_f1"].map(ua),
               "До LLM: база → з перевіркою": [f"{ua_pct(a)} → {ua_pct(b)}" for a, b in
                                              zip(e8b["base_llm_share"], e8b["gated_llm_share"])],
               "p (з перевіркою vs LLM-only)": e8b["p_vs_llm_only"].map(lambda v: "< 0,001" if v < 0.001 else ua(v)),
               "p (з перевіркою vs база)": e8b["p_vs_base"].map(lambda v: "< 0,001" if v < 0.001 else ua(v)),
           }).to_markdown(index=False),
           "\nПеревірка вимкнена за замовчуванням: на чистих даних вона збільшує частку звернень до LLM; "
           "її варто вмикати для джерел з ненадійними MCC.\n"]

    (RES / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print("Таблиці:", TAB, "та", RES / "tables.md")

    # ================= РИСУНКИ =================
    draw_cascade_scheme(list(t5["Тестова"]), sel5["tau2"], sel5["tau3"], e5["config"]["rag_k"], len(test))

    # Рис. 1 — macro-F1 з 95 % ДІ
    d = t2.sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(d["Метод"], d["macro_f1"], color=d["Група"].map(GROUP_COLORS), alpha=.9)
    ax.errorbar(d["macro_f1"], d["Метод"], xerr=[d["macro_f1"] - d["ci_lo"], d["ci_hi"] - d["macro_f1"]],
                fmt="none", ecolor="#1E293B", capsize=3, lw=1)
    for i, r in enumerate(d.itertuples()):
        ax.text(r.ci_hi + 0.004, i, ua(r.macro_f1), va="center", fontsize=10)
    ax.set_xlim(0.7, 1.03)
    ax.xaxis.set_major_formatter(COMMA)
    ax.set_xlabel("macro-F1 на тестовій вибірці (95 % бутстреп-ДІ)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLORS.values()]
    ax.legend(handles, GROUP_COLORS.keys(), loc="lower right", frameon=True)
    save(fig, "fig01_macro_f1_methods")

    # Рис. 2 — якість vs вартість
    d = t2[t2["usd_1000"] > 0]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for r in d.itertuples():
        ax.scatter(r.usd_1000, r.macro_f1, s=110 if r.key == "cascade" else 70, color=GROUP_COLORS[r.Група],
                   marker="*" if r.key == "cascade" else "o", zorder=3, edgecolor="white", linewidth=.8)
        ax.annotate(r.Метод.replace(" (запропонований)", ""), (r.usd_1000, r.macro_f1), xytext=(7, 4),
                    textcoords="offset points", fontsize=10)
    ax.set_xscale("log")
    ax.set_xlim(d["usd_1000"].min() / 2, d["usd_1000"].max() * 6)
    ax.xaxis.set_major_formatter(COMMA)
    ax.yaxis.set_major_formatter(COMMA)
    ax.set_xlabel("Вартість обробки 1000 транзакцій, $ (логарифмічна шкала)")
    ax.set_ylabel("macro-F1 (test)")
    save(fig, "fig02_quality_vs_cost")

    # Рис. 3 — рівні каскаду
    fig, ax = plt.subplots(figsize=(8, 2.3))
    left = np.zeros(2)
    for i, name in enumerate(LEVEL_NAMES):
        vals = np.array([t5.iloc[i]["Валідаційна"], t5.iloc[i]["Тестова"]])
        ax.barh(["Валідаційна", "Тестова"], vals, left=left, color=LEVEL_COLORS[i], label=name)
        for j, v in enumerate(vals):
            if v > 0.05:
                ax.text(left[j] + v / 2, j, ua_pct(v), ha="center", va="center", color="white", fontsize=10)
        left += vals
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlim(0, 1)
    ax.legend(ncol=4, bbox_to_anchor=(0.5, -0.35), loc="upper center", frameon=False)
    ax.grid(False)
    save(fig, "fig03_cascade_levels")

    # Рис. 4 — компроміс τ2 (val)
    grid = pd.read_csv(latest("e5_grid_val_*.csv"))
    g = grid[grid.tau3 == sel5["tau3"]].sort_values("llm_share")
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.plot(g["llm_share"], g["macro_f1"], "-o", color="#6366F1", lw=2)
    for r in g.drop_duplicates(["llm_share", "macro_f1"]).itertuples():
        ax.annotate(f"τ2={ua(r.tau2, 2)}", (r.llm_share, r.macro_f1), xytext=(4, 6), textcoords="offset points",
                    fontsize=9)
    sel_row = g[g.tau2 == sel5["tau2"]].iloc[0]
    ax.scatter(sel_row.llm_share, sel_row.macro_f1, s=220, marker="*", color="#DB2777", zorder=4, label="обрані пороги")
    ax.axhline(sel5["llm_only_val"]["macro_f1"], ls="--", color="#64748B", label="LLM + RAG для кожної транзакції")
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(COMMA)
    ax.set_xlabel("Частка звернень до LLM (валідаційна вибірка)")
    ax.set_ylabel("macro-F1")
    ax.legend(loc="lower right")
    save(fig, "fig04_tradeoff_tau2")

    # Рис. 5 — сітка τ2 × τ3
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, title, fmt, cmap in [(axes[0], "macro_f1", "macro-F1", ".3f", "Purples"),
                                      (axes[1], "share_l4_expert", "Частка до експерта", ".1%", "Oranges")]:
        piv = grid.pivot(index="tau2", columns="tau3", values=col)
        piv.index = [ua(v, 2) if v <= 1 else "вимк." for v in piv.index]
        piv.columns = [ua(v, 2) for v in piv.columns]
        annot = piv.map(lambda v: (f"{v:{fmt}}").replace(".", ","))
        sns.heatmap(piv, annot=annot, fmt="", cmap=cmap, ax=ax, cbar=False, annot_kws={"fontsize": 8})
        ax.set_title(title)
        ax.set_xlabel("τ3")
        ax.set_ylabel("τ2")
    save(fig, "fig05_tau_grid_val")

    # Рис. 6 — матриця помилок каскаду
    cm = confusion_matrix(test["gold"], test["cascade_pred"], labels=CATS)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=CATS, yticklabels=CATS, ax=ax,
                mask=cm == 0, linewidths=.5, linecolor="#E2E8F0")
    ax.set_xlabel("Прогноз каскаду")
    ax.set_ylabel("Еталонна категорія")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    save(fig, "fig06_confusion_cascade")

    # Рис. 7 — F1 за класами
    fig, ax = plt.subplots(figsize=(9, 6.5))
    hm = t4.drop(columns="Підтримка (test)")
    sns.heatmap(hm, annot=hm.map(lambda v: ua(v, 2)), fmt="", cmap="RdYlGn", vmin=0, vmax=1, ax=ax,
                cbar_kws={"format": COMMA})
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    ax.set_ylabel("")
    save(fig, "fig07_per_class_f1")

    # Рис. 8 — діаграми надійності (val)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (key, title) in zip(axes, [("embraw", "Рівень 2 без калібрування"), ("emb", "Рівень 2, sigmoid-калібрування"),
                                       ("rag3_nano", "Рівень 3: LLM + RAG")]):
        conf = val[f"{key}_conf"].to_numpy(float)
        ok = (val[f"{key}_pred"] == val["gold"]).to_numpy(float)
        bins = np.linspace(0, 1, 11)
        mids, accs, ns = [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum():
                mids.append(conf[m].mean())
                accs.append(ok[m].mean())
                ns.append(m.sum())
        ax.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1)
        ax.plot(mids, accs, "-", color="#6366F1", alpha=.5)
        ax.scatter(mids, accs, s=[20 + 2.2 * n for n in ns], color="#6366F1", zorder=3)  # розмір ∝ кількості
        for x_, y_, n_ in zip(mids, accs, ns):
            ax.annotate(str(n_), (x_, y_), xytext=(3, -11), textcoords="offset points", fontsize=8, color="#64748B")
        ece = expected_calibration_error(val["gold"], val[f"{key}_pred"], conf)
        ax.set_title(f"{title}\nECE = {ua(ece)}")
        ax.set_xlabel("Впевненість")
        ax.set_ylabel("Фактична точність")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.05)
        ax.xaxis.set_major_formatter(COMMA)
        ax.yaxis.set_major_formatter(COMMA)
    save(fig, "fig08_reliability_val")

    # Рис. 9 — E6: частка і точність залежно від порогу впевненості
    ts = np.round(np.arange(0.3, 1.0, 0.05), 2)
    share = [(lab.confidence >= t).mean() for t in ts]
    acc = [lab[lab.confidence >= t].ok.mean() for t in ts]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(ts, acc, "-o", color="#10B981", label="точність прийнятих міток")
    ax.plot(ts, share, "-s", color="#6366F1", label="частка прийнятих автоматично")
    ax.xaxis.set_major_formatter(COMMA)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("Поріг впевненості LLM")
    ax.set_ylim(0.6, 1.01)
    ax.legend(loc="lower left")
    save(fig, "fig09_e6_confidence")

    # Рис. 10 — E7
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.barh(t8["Поле"][::-1], t8["Точність"][::-1], color="#8B5CF6")
    for i, v in enumerate(t8["Точність"][::-1]):
        ax.text(v + 0.005, i, ua(v), va="center", fontsize=10)
    ax.set_xlim(0.8, 1.04)
    ax.xaxis.set_major_formatter(COMMA)
    ax.set_xlabel("Точність (n = 120)")
    save(fig, "fig10_e7_fields")

    # Рис. 11 — E8: стійкість до шуму MCC
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for kind, color, label in [("missing", "#3B82F6", "MCC відсутній"), ("wrong", "#EF4444", "MCC неправильний")]:
        d = pd.concat([e8[e8.kind == "clean"], e8[e8.kind == kind]]).sort_values("p")
        axes[0].plot(d["p"], d["cascade_macro_f1"], "-o", color=color, label=f"каскад · {label}")
        axes[0].plot(d["p"], d["llm_only_macro_f1"], "--s", color=color, alpha=.55, label=f"LLM-only · {label}")
        axes[1].plot(d["p"], d["llm_share"], "-o", color=color, label=f"до LLM · {label}")
        axes[1].plot(d["p"], d["share_l4"], ":^", color=color, alpha=.7, label=f"до експерта · {label}")
    axes[0].set_ylabel("macro-F1 (test)")
    axes[1].set_ylabel("Частка транзакцій")
    axes[0].yaxis.set_major_formatter(COMMA)
    axes[1].yaxis.set_major_formatter(PCT)
    for ax in axes:
        ax.set_xlabel("Частка транзакцій із зіпсованим MCC")
        ax.xaxis.set_major_formatter(PCT)
        ax.legend(fontsize=9, loc="best")
    save(fig, "fig11_e8_mcc_noise")

    # Рис. 12 — E8b: перевірка узгодженості при неправильних MCC
    d = pd.concat([e8b[e8b.kind == "clean"], e8b[e8b.kind == "wrong"]]).sort_values("p")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    axes[0].plot(d["p"], d["base_macro_f1"], "-o", color="#94A3B8", label="базовий каскад")
    axes[0].plot(d["p"], d["gated_macro_f1"], "-o", color="#DB2777", label="каскад з перевіркою MCC")
    axes[0].plot(d["p"], d["llm_only_macro_f1"], "--s", color="#8B5CF6", label="LLM-only")
    axes[0].set_ylabel("macro-F1 (test)")
    axes[0].yaxis.set_major_formatter(COMMA)
    axes[1].plot(d["p"], d["base_llm_share"], "-o", color="#94A3B8", label="базовий каскад")
    axes[1].plot(d["p"], d["gated_llm_share"], "-o", color="#DB2777", label="каскад з перевіркою MCC")
    axes[1].set_ylabel("Частка звернень до LLM")
    axes[1].yaxis.set_major_formatter(PCT)
    for ax in axes:
        ax.set_xlabel("Частка транзакцій з неправильним MCC")
        ax.xaxis.set_major_formatter(PCT)
        ax.legend(loc="best")
    save(fig, "fig12_e8b_mcc_gate")

    print("Рисунки:", FIG)


if __name__ == "__main__":
    main()

"""Association Rule Mining (FP-Growth, Apriori, and pure-Python fallback) + Bundle Recommender."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd


def run_apriori_mlxtend(
    basket_df: pd.DataFrame,
    min_support: float = 0.05,
    min_confidence: float = 0.2,
    min_lift: float = 1.0,
):
    try:
        from mlxtend.frequent_patterns import apriori, association_rules

        frequent_itemsets = apriori(basket_df, min_support=min_support, use_colnames=True)
        if frequent_itemsets.empty:
            return pd.DataFrame(), pd.DataFrame()
        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
        if not rules.empty and min_lift > 0:
            rules = rules[rules["lift"] >= min_lift]
        return frequent_itemsets, rules
    except Exception:
        return None, None


def run_fpgrowth_mlxtend(
    basket_df: pd.DataFrame,
    min_support: float = 0.05,
    min_confidence: float = 0.2,
    min_lift: float = 1.0,
):
    try:
        from mlxtend.frequent_patterns import association_rules, fpgrowth

        frequent_itemsets = fpgrowth(basket_df, min_support=min_support, use_colnames=True)
        if frequent_itemsets.empty:
            return pd.DataFrame(), pd.DataFrame()
        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
        if not rules.empty and min_lift > 0:
            rules = rules[rules["lift"] >= min_lift]
        return frequent_itemsets, rules
    except Exception:
        return None, None


def run_association_mining_native(
    basket_df: pd.DataFrame,
    min_support: float = 0.05,
    min_confidence: float = 0.2,
    min_lift: float = 1.0,
    max_len: int = 3,
):
    """Dependency-free native Apriori implementation."""
    n_transactions = len(basket_df)
    item_counts = basket_df.sum(axis=0)
    freq_items = {
        frozenset([col]): float(count / n_transactions)
        for col, count in item_counts.items()
        if (count / n_transactions) >= min_support
    }

    current_freq = list(freq_items.keys())
    all_frequent = dict(freq_items)

    for k in range(2, max_len + 1):
        candidates = set()
        for i in range(len(current_freq)):
            for j in range(i + 1, len(current_freq)):
                union = current_freq[i].union(current_freq[j])
                if len(union) == k:
                    candidates.add(union)

        valid_freq = []
        for cand in candidates:
            supp = float(basket_df[list(cand)].all(axis=1).sum() / n_transactions)
            if supp >= min_support:
                all_frequent[cand] = supp
                valid_freq.append(cand)
        current_freq = valid_freq
        if not current_freq:
            break

    frequent_df = pd.DataFrame(
        [{"itemsets": s, "support": sup, "length": len(s)} for s, sup in all_frequent.items()]
    )
    if not frequent_df.empty:
        frequent_df = frequent_df.sort_values(by="support", ascending=False).reset_index(drop=True)

    rules_rows = []
    for itemset, supp_xy in all_frequent.items():
        if len(itemset) >= 2:
            items_list = list(itemset)
            for r in range(1, len(items_list)):
                for ante_tuple in itertools.combinations(items_list, r):
                    antecedents = frozenset(ante_tuple)
                    consequents = itemset - antecedents
                    supp_x = all_frequent.get(antecedents)
                    supp_y = all_frequent.get(consequents)
                    if supp_x and supp_y and supp_x > 0 and supp_y > 0:
                        conf = supp_xy / supp_x
                        lift = supp_xy / (supp_x * supp_y)
                        conv = (1.0 - supp_y) / (1.0 - conf) if (1.0 - conf) > 1e-6 else np.inf
                        if conf >= min_confidence and lift >= min_lift:
                            rules_rows.append(
                                {
                                    "antecedents": antecedents,
                                    "consequents": consequents,
                                    "antecedent support": supp_x,
                                    "consequent support": supp_y,
                                    "support": supp_xy,
                                    "confidence": conf,
                                    "lift": lift,
                                    "conviction": conv,
                                }
                            )

    rules_df = pd.DataFrame(rules_rows)
    if not rules_df.empty:
        rules_df = rules_df.sort_values(by="lift", ascending=False).reset_index(drop=True)
    return frequent_df, rules_df


def mine_rules(
    basket_df: pd.DataFrame,
    algorithm: str = "auto",
    min_support: float = 0.05,
    min_confidence: float = 0.2,
    min_lift: float = 1.0,
):
    """Unified association rule mining entry point (`auto`, `fpgrowth`, `apriori`, `native`)."""
    if algorithm == "fpgrowth":
        freq, rules = run_fpgrowth_mlxtend(basket_df, min_support, min_confidence, min_lift)
        if freq is not None:
            return freq, rules
    elif algorithm == "apriori":
        freq, rules = run_apriori_mlxtend(basket_df, min_support, min_confidence, min_lift)
        if freq is not None:
            return freq, rules
    elif algorithm == "native":
        return run_association_mining_native(basket_df, min_support, min_confidence, min_lift)

    freq, rules = run_fpgrowth_mlxtend(basket_df, min_support, min_confidence, min_lift)
    if freq is not None and not freq.empty:
        return freq, rules

    freq, rules = run_apriori_mlxtend(basket_df, min_support, min_confidence, min_lift)
    if freq is not None and not freq.empty:
        return freq, rules

    return run_association_mining_native(basket_df, min_support, min_confidence, min_lift)


def recommend_services(chosen_items: list[str], rules_df: pd.DataFrame, top_k: int = 5) -> list[dict]:
    """Recommend cross-sell/up-sell ancillary services based on mined association rules."""
    if rules_df.empty or not chosen_items:
        return []

    chosen_set = set(chosen_items)
    recommendations = []
    for _, row in rules_df.iterrows():
        ante = set(row["antecedents"])
        cons = set(row["consequents"])
        if ante.issubset(chosen_set):
            diff = cons - chosen_set
            if diff:
                recommendations.append(
                    {
                        "recommended_services": ", ".join(sorted(diff)),
                        "based_on": ", ".join(sorted(ante)),
                        "confidence": float(row["confidence"]),
                        "lift": float(row["lift"]),
                        "support": float(row["support"]),
                    }
                )

    rec_df = pd.DataFrame(recommendations)
    if rec_df.empty:
        return []
    rec_df = rec_df.sort_values(by=["lift", "confidence"], ascending=[False, False])
    return rec_df.drop_duplicates(subset=["recommended_services"]).head(top_k).to_dict(orient="records")

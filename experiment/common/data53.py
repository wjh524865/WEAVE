"""Original Section 5.3 CSV loading and consistency checks."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[2] / 'results/paper/02_mechanisms/data'

AGE_LABELS = ["0.0-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.4", "0.4-0.5",
              "0.5-0.7", "0.7-0.9", "0.9-1.2", "1.2-1.5", ">1.5"]


AGE_FIELDS = ["age_0_0_1_pct", "age_0_1_0_2_pct", "age_0_2_0_3_pct",
              "age_0_3_0_4_pct", "age_0_4_0_5_pct", "age_0_5_0_7_pct",
              "age_0_7_0_9_pct", "age_0_9_1_2_pct", "age_1_2_1_5_pct", "age_gt_1_5_pct"]


ROLES = ("R0", "R1", "R2")


SOURCES = ("role-dictionary.csv", "role-formation-and-lifetime.csv", "role-waf-vs-balance.csv",
           "cluster-lifetime-composition-by-window.csv", "role-formation-by-window.csv")


def read_csv(name):
    with (HERE / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def vector(row):
    values = np.array([float(row[key]) for key in AGE_FIELDS]) / 100
    assert np.all((values >= 0) & (values <= 1)) and 0 < values.sum() <= 1+1e-6
    return values


def load_data():
    dictionary = {row["role"]: row for row in read_csv(SOURCES[0])}
    formation = {(row["role"], row["stage"]): row for row in read_csv(SOURCES[1])}
    waf = read_csv(SOURCES[2])
    cluster = read_csv(SOURCES[3])
    windows = read_csv(SOURCES[4])
    assert set(dictionary) == {*ROLES, "Neutral"}
    assert sum(int(row["ssd_count"]) for row in dictionary.values()) == 64
    global_row = next(row for row in cluster
                      if float(row["wss_start"]) == 4 and float(row["wss_end"]) == 6)
    for role in ROLES:
        indices = [AGE_LABELS.index(x) for x in dictionary[role]["dictionary_components"].split("|")]
        for stage in ("before", "after"):
            row = formation[role, stage]
            assert int(row["ssd_count"]) == int(dictionary[role]["ssd_count"])
            assert abs(vector(row)[indices].sum()*100-float(row["role_component_fraction_pct"])) < 1e-4
        assert abs(float(windows[0][role+"_pct"])
                   - float(formation[role, "after"]["role_component_fraction_pct"])) < .01
    for row in cluster:
        vector(row)
    for row in waf:
        predicted = float(row["weave_waf"])-float(row["balance_mean_waf"])
        assert abs(predicted-float(row["waf_delta"])) < 2e-6
        reduction = -predicted/(float(row["balance_mean_waf"])-1)*100
        assert abs(reduction-float(row["gc_per_host_reduction_pct"])) < 1e-3
    assert max(float(row["balance_mean_waf"]) for row in waf) - min(
        float(row["balance_mean_waf"]) for row in waf) < 1e-6
    assert set(row["role"] for row in waf) == {*ROLES, "Neutral", "Cluster"}
    return {"dictionary": dictionary, "formation": formation, "waf": waf,
            "cluster": cluster, "windows": windows, "global": vector(global_row)}

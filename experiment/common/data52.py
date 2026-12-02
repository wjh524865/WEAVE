"""Original Section 5.2 accounting; paths adapted for this package."""
from __future__ import annotations
import csv
from decimal import Decimal
from pathlib import Path
SOURCE = Path(__file__).resolve().parents[2] / 'results/paper/01_overall/data/physical-write-by-epoch.csv'
# Scheme identifiers only; visual styles are owned by make_layout_figures.
SCHEMES = ('no_migration', 'balance', 'cluster_simple_balance', 'weave')

ZERO = Decimal(0)


COMPONENTS = ("host_gc_write_tib", "migration_write_tib", "migration_gc_write_tib")


MAIN_EPOCHS = tuple(range(3, 8))


STEADY_EPOCHS = tuple(range(4, 8))


def load_rows():
    with SOURCE.open(newline="", encoding="utf-8") as stream:
        raw = list(csv.DictReader(stream))
    data = {}
    for row in raw:
        scheme, epoch = row["scheme"], int(row["epoch"])
        if scheme not in SCHEMES or (scheme, epoch) in data:
            raise ValueError(f"Unexpected scheme or duplicate row: {scheme}, {epoch}")
        values = {key: Decimal(row[key]) for key in ("host_write_tib", *COMPONENTS)}
        if any(value < 0 for value in values.values()):
            raise ValueError("Negative write volume")
        data[scheme, epoch] = values
    for scheme in SCHEMES:
        assert {e for name, e in data if name == scheme} == set(range(8))
        for epoch in range(8):
            assert abs(data[scheme, epoch]["host_write_tib"]
                       - data["no_migration", epoch]["host_write_tib"]) < Decimal("0.00001")
        assert data[scheme, 7]["migration_write_tib"] == 0
        assert data[scheme, 7]["migration_gc_write_tib"] == 0
    aligned = {}
    for (scheme, epoch), row in data.items():
        previous = data.get((scheme, epoch - 1), {})
        values = dict(row)
        for key in COMPONENTS[1:]:
            values[key] = previous.get(key, ZERO)
        values["extra_write_tib"] = sum((values[key] for key in COMPONENTS), ZERO)
        aligned[scheme, epoch] = values
    # The source has no nonzero terminal migration; shifting must conserve all copies.
    for scheme in SCHEMES:
        for key in COMPONENTS[1:]:
            assert sum((data[scheme, e][key] for e in range(8)), ZERO) == sum(
                (aligned[scheme, e][key] for e in range(8)), ZERO)
    return data, aligned


def aggregate(aligned, scheme, epochs):
    return {
        key: sum((aligned[scheme, epoch][key] for epoch in epochs), ZERO)
        for key in ("host_write_tib", *COMPONENTS, "extra_write_tib")
    }


def cumulative_points(aligned, scheme):
    reference_initial = sum((aligned["no_migration", 3][key] for key in COMPONENTS[1:]), ZERO)
    scheme_initial = sum((aligned[scheme, 3][key] for key in COMPONENTS[1:]), ZERO)
    points = [(6, "before_initial_migration", ZERO),
              (6, "after_initial_migration", reference_initial - scheme_initial)]
    saved = ZERO
    for epoch in MAIN_EPOCHS:
        saved += aligned["no_migration", epoch]["extra_write_tib"] - aligned[scheme, epoch]["extra_write_tib"]
        points.append((2*epoch+2, "cycle_end", saved))
    return points

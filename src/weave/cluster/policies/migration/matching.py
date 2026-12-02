"""Deterministic matching primitives shared by migration policies."""
from __future__ import annotations

from typing import Sequence


def maximum_weight_assignment(
    weights: Sequence[Sequence[float]],
) -> tuple[int, ...]:
    """Return one selected column per row using Hungarian matching.

    Rows and columns are consumed in their supplied order, so equal-weight
    alternatives have a deterministic result without an optional native
    dependency.  Callers must provide a non-empty square matrix.
    """

    size = len(weights)
    if size == 0 or any(len(row) != size for row in weights):
        raise ValueError("maximum-weight matching requires a non-empty square matrix")
    maximum = max(max(row) for row in weights)
    costs = [[maximum - value for value in row] for row in weights]
    row_potential = [0.0] * (size + 1)
    column_potential = [0.0] * (size + 1)
    matched_row = [0] * (size + 1)
    predecessor = [0] * (size + 1)

    for row in range(1, size + 1):
        matched_row[0] = row
        minimum_reduced_cost = [float("inf")] * (size + 1)
        visited = [False] * (size + 1)
        column = 0
        while True:
            visited[column] = True
            active_row = matched_row[column]
            delta = float("inf")
            next_column = 0
            for candidate in range(1, size + 1):
                if visited[candidate]:
                    continue
                reduced_cost = (
                    costs[active_row - 1][candidate - 1]
                    - row_potential[active_row]
                    - column_potential[candidate]
                )
                if reduced_cost < minimum_reduced_cost[candidate]:
                    minimum_reduced_cost[candidate] = reduced_cost
                    predecessor[candidate] = column
                if minimum_reduced_cost[candidate] < delta:
                    delta = minimum_reduced_cost[candidate]
                    next_column = candidate
            for candidate in range(size + 1):
                if visited[candidate]:
                    row_potential[matched_row[candidate]] += delta
                    column_potential[candidate] -= delta
                else:
                    minimum_reduced_cost[candidate] -= delta
            column = next_column
            if matched_row[column] == 0:
                break
        while True:
            previous = predecessor[column]
            matched_row[column] = matched_row[previous]
            column = previous
            if column == 0:
                break

    assignment = [-1] * size
    for column in range(1, size + 1):
        assignment[matched_row[column] - 1] = column - 1
    if any(column < 0 for column in assignment):
        raise ValueError("maximum-weight matching did not produce a complete assignment")
    return tuple(assignment)

"""Tests for transport.py. Run with:  pip install pytest   then   pytest"""
from transport import solve


def test_known_example():
    cost = [[61, 72, 45, 55, 66],
            [69, 78, 60, 49, 56],
            [59, 66, 63, 61, 47]]
    plan, z = solve(cost, [15, 20, 15], [11, 12, 9, 10, 8], verbose=False)
    assert abs(z - 2816) < 1e-9


def test_supply_exceeds_demand_adds_dummy_market():
    cost = [[4, 6], [5, 3]]
    plan, z = solve(cost, [30, 30], [20, 25], verbose=False)   # supply 60, demand 45
    assert z > 0


def test_demand_exceeds_supply_adds_dummy_source():
    cost = [[4, 6, 8], [5, 3, 7]]
    plan, z = solve(cost, [20, 20], [15, 15, 20], verbose=False)  # supply 40, demand 50
    assert z > 0


def test_single_cell():
    plan, z = solve([[7]], [10], [10], verbose=False)
    assert z == 70

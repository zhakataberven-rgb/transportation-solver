"""
Transportation Problem Solver
-----------------------------
Finds a starting solution with the Least Cost Method, then improves it with the
MODI (u-v) method until it is optimal. Prints every step so you can follow the
working by hand (this is what examiners and recruiters like to see).

Run:    python transport.py
Needs:  pip install numpy scipy
"""
import numpy as np
from scipy.optimize import linprog


# ----------------------------------------------------------------------------
# 1. Make the problem balanced (add a dummy source or market if needed)
# ----------------------------------------------------------------------------
def balance(cost, supply, demand):
    cost = np.array(cost, dtype=float)
    supply = list(supply)
    demand = list(demand)
    gap = sum(supply) - sum(demand)
    if gap > 0:      # more supply than demand -> add a dummy market
        cost = np.hstack([cost, np.zeros((cost.shape[0], 1))])
        demand.append(gap)
    elif gap < 0:    # more demand than supply -> add a dummy source
        cost = np.vstack([cost, np.zeros((1, cost.shape[1]))])
        supply.append(-gap)
    return cost, supply, demand


# ----------------------------------------------------------------------------
# 2. Least Cost Method (starting solution)
# ----------------------------------------------------------------------------
def least_cost(cost, supply, demand, verbose=True):
    m, n = cost.shape
    s, d = list(supply), list(demand)
    rows, cols = set(range(m)), set(range(n))
    alloc = {}
    step = 1
    while rows and cols:
        # cheapest cell among rows/columns that are still open
        c, i, j = min((cost[i, j], i, j) for i in rows for j in cols)
        q = int(min(s[i], d[j]))
        alloc[(i, j)] = int(q)
        if verbose:
            print(f"  Step {step}: cell (S{i+1},M{j+1}) cost {c:g}: "
                  f"allocate min({s[i]},{d[j]}) = {q}")
        s[i] -= q
        d[j] -= q
        # Close the row or the column that is finished. If BOTH finish at once
        # (a "degenerate" case) close only one of them, so the other one stays
        # open and receives a zero allocation later. This keeps m+n-1 basic cells.
        if s[i] == 0 and d[j] == 0:
            if len(rows) > 1:
                rows.discard(i)
            elif len(cols) > 1:
                cols.discard(j)
            else:
                rows.discard(i); cols.discard(j)
        elif s[i] == 0:
            rows.discard(i)
        else:
            cols.discard(j)
        step += 1
    return alloc


# ----------------------------------------------------------------------------
# 3. MODI optimality test and improvement
# ----------------------------------------------------------------------------
def duals(alloc, cost):
    """Solve u_i + v_j = c_ij on the basic cells, with u_1 = 0."""
    u, v = {0: 0.0}, {}
    changed = True
    while changed:
        changed = False
        for (i, j) in alloc:
            if i in u and j not in v:
                v[j] = float(cost[i, j] - u[i]); changed = True
            elif j in v and i not in u:
                u[i] = float(cost[i, j] - v[j]); changed = True
    return u, v


def find_loop(basic, enter):
    """Closed loop of alternating horizontal/vertical moves through basic cells."""
    path = [enter]

    def dfs(cell, horizontal):
        i, j = cell
        for b in sorted(basic):
            if b in path:
                continue
            if horizontal and b[0] != i:
                continue
            if not horizontal and b[1] != j:
                continue
            path.append(b)
            closes = (b[1] == enter[1]) if horizontal else (b[0] == enter[0])
            if len(path) >= 4 and closes:
                return True
            if dfs(b, not horizontal):
                return True
            path.pop()
        return False

    if not dfs(enter, True):
        raise RuntimeError("No closed loop found (check the allocation).")
    return path


def total_cost(alloc, cost):
    return float(sum(cost[i, j] * q for (i, j), q in alloc.items()))


def modi(alloc, cost, verbose=True):
    it = 1
    while True:
        u, v = duals(alloc, cost)
        m, n = cost.shape
        d = {(i, j): float(cost[i, j] - u[i] - v[j])
             for i in range(m) for j in range(n) if (i, j) not in alloc}
        if verbose:
            print(f"\nIteration {it}: cost = {total_cost(alloc, cost):g}")
            print("  u =", [round(u[i], 4) for i in range(m)],
                  " v =", [round(v[j], 4) for j in range(n)])
            print("  reduced costs:", {f"({i+1},{j+1})": round(x, 4) for (i, j), x in d.items()})
        if not d:                       # no non-basic cells (tiny problem): already optimal
            return alloc
        worst = min(d, key=d.get)
        if d[worst] >= -1e-9:
            if verbose:
                print("  All reduced costs >= 0  ->  OPTIMAL")
            return alloc
        loop = find_loop(set(alloc), worst)
        signs = [+1 if k % 2 == 0 else -1 for k in range(len(loop))]
        theta = min(alloc[c] for c, sg in zip(loop, signs) if sg < 0)
        new = dict(alloc)
        new[worst] = 0
        for c, sg in zip(loop, signs):
            new[c] += sg * theta
        leaving = [c for c, sg in zip(loop, signs) if sg < 0 and new[c] == 0][0]
        del new[leaving]
        if verbose:
            print(f"  Enter (S{worst[0]+1},M{worst[1]+1}) with d = {d[worst]:g}; "
                  f"theta = {theta}; leaving (S{leaving[0]+1},M{leaving[1]+1})")
        alloc = new
        it += 1


# ----------------------------------------------------------------------------
# 4. Independent check with a linear-programming solver
# ----------------------------------------------------------------------------
def check_with_lp(cost, supply, demand):
    m, n = cost.shape
    A_eq, b_eq = [], []
    for i in range(m):
        row = np.zeros(m * n); row[i * n:(i + 1) * n] = 1
        A_eq.append(row); b_eq.append(supply[i])
    for j in range(n):
        row = np.zeros(m * n); row[j::n] = 1
        A_eq.append(row); b_eq.append(demand[j])
    res = linprog(cost.flatten(), A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    return res.fun


def solve(cost, supply, demand, verbose=True):
    cost, supply, demand = balance(cost, supply, demand)
    if verbose:
        print("Least Cost Method:")
    start = least_cost(cost, supply, demand, verbose)
    if verbose:
        print(f"  Starting cost = {total_cost(start, cost):g}")
    best = modi(start, cost, verbose)
    z = total_cost(best, cost)
    lp = check_with_lp(cost, supply, demand)
    if verbose:
        print("\nOPTIMAL PLAN (source -> market : quantity)")
        for (i, j), q in sorted(best.items()):
            print(f"  S{i+1} -> M{j+1} : {q}")
        print(f"Minimum cost = {z:g}   (LP solver check: {lp:g})")
    assert abs(z - lp) < 1e-6, "MODI result and LP solver disagree!"
    return best, z


if __name__ == "__main__":
    # Example: 3 sources, 5 markets (rail costs from a past assignment)
    cost = [[61, 72, 45, 55, 66],
            [69, 78, 60, 49, 56],
            [59, 66, 63, 61, 47]]
    supply = [15, 20, 15]
    demand = [11, 12, 9, 10, 8]
    solve(cost, supply, demand)

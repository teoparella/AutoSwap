from __future__ import annotations
from typing import List, Tuple, Optional
import networkx as nx
from qiskit import QuantumCircuit
import random
from qiskit.transpiler import CouplingMap
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import SabreLayout, SabreSwap, ApplyLayout

Pair = Tuple[int, int]
Round = List[Pair]


def round_robin_matchings(n: int, *, directed: bool = False) -> List[Round]:
    """
    Generate a deterministic round-robin schedule of perfect matchings, replicating an all-to-all ansatz.

    For even n:
      - Returns (n-1) rounds
      - Each round has n/2 disjoint pairs
      - Across all rounds, every unordered pair {i,j} appears exactly once

    For odd n:
      - Internally adds a dummy "bye" node, so rounds still work;
        pairs involving the dummy are dropped.

    Args:
        n: number of qubits/players (>= 2)
        directed: if True, assign an orientation to each pair (useful for CX direction).
                  Orientation is balanced by a simple alternating rule.

    Returns:
        rounds: list of rounds, each a list of pairs (i, j)
    """
    if n < 2:
        raise ValueError("n must be >= 2")

    # If n is odd, add a dummy node; we'll drop any pair containing it.
    dummy: Optional[int] = None
    if n % 2 == 1:
        dummy = n
        N = n + 1
    else:
        N = n

    # Circle method: fix the first element, rotate the rest.
    fixed = 0
    others = list(range(1, N))

    rounds: List[Round] = []
    for r in range(N - 1):
        arr = [fixed] + others

        pairs: Round = []
        for i in range(N // 2):
            a = arr[i]
            b = arr[N - 1 - i]

            # Drop dummy pairs for odd original n
            if dummy is not None and (a == dummy or b == dummy):
                continue

            if directed:
                # Simple alternating orientation to avoid always same control/target bias.
                if (r + i) % 2 == 0:
                    pairs.append((a, b))
                else:
                    pairs.append((b, a))
            else:
                pairs.append((a, b))

        rounds.append(pairs)

        # Rotate: move last of "others" to the front (any consistent rotation works)
        others = [others[-1]] + others[:-1]

    return rounds



def verify_all_pairs_covered(n: int, rounds: List[Round]) -> None:
    """Raises AssertionError if coverage/disjointness properties fail (for even n)."""
    if n % 2 != 0:
        raise ValueError("This verifier is for even n only (odd n uses a dummy/bye).")

    for r, pairs in enumerate(rounds):
        used = set()
        for a, b in pairs:
            assert a != b
            assert a not in used and b not in used, f"Round {r} not disjoint."
            used.add(a); used.add(b)
        assert len(pairs) == n // 2, f"Round {r} should have {n//2} pairs."
        assert len(used) == n, f"Round {r} should cover all qubits."

    seen = set()
    for pairs in rounds:
        for a, b in pairs:
            seen.add(tuple(sorted((a, b))))
    expected = n * (n - 1) // 2
    assert len(seen) == expected, f"Expected {expected} unique pairs, got {len(seen)}."
    assert len(rounds) == n - 1, f"Expected {n-1} rounds, got {len(rounds)}."



def weighted_depth(circ, costs, ignore_barriers=True, default_cost=0):
    """
    Compute an circuit weighted depth:
      - each instruction has a duration given by `costs[name]` or `default_cost`
      - instructions on shared qubits cannot overlap
      - returns the makespan (max finish time)
    """
    t_free = [0] * circ.num_qubits

    for inst, qargs, cargs in circ.data:
        name = inst.name

        if ignore_barriers and name == "barrier":
            continue

        duration = costs.get(name, default_cost)
        if duration == 0:
            continue 

        q_idxs = [circ.find_bit(q).index for q in qargs]
        start  = max(t_free[i] for i in q_idxs)
        end    = start + duration

        for i in q_idxs:
            t_free[i] = end

    return max(t_free) if t_free else 0


def Compile_AllToAll_Sabre(graph,Cost_EntanglingGate=17,Cost_Swap = 9):
    ''' Compile an all-to-all circuit on a given coupling graph using SABRE routing.
        Returns weighted depth and number of SWAPs inserted.
    Args:
        graph: list of edges [(a,b), ...] defining the coupling map
        Cost_EntanglingGate: depth cost assigned to each entangling gate for weighted depth calculation. Set to 17 by default (Single+Double excitation depth in CNOTs)
        Cost_Swap: depth cost assigned to each SWAP gate for weighted depth calculation. Set to 9 by default (each MO swap has 3 Fswap with cost 3 each)

    Returns:
        wdepth: weighted depth of the compiled circuit
        num_swaps: number of SWAPs inserted during routing
    '''
    G = nx.Graph()
    G.add_edges_from(graph)
    n = len(G.nodes)
    seed = 123                  # set for reproducibility (SABRE is stochastic)
    pairs_by_round = round_robin_matchings(n)
    rng = random.Random(seed) 
    rng.shuffle(pairs_by_round)
    for r in pairs_by_round:
        rng.shuffle(r)
    verify_all_pairs_covered(n, pairs_by_round) #Safety check

    qc = QuantumCircuit(n)

    for r, pairs in enumerate(pairs_by_round):
        for a, b in pairs:
            qc.cx(a, b)          # We use CX as a dummy entangling gate (Here we consider CX = SINGLE+DOUBLE excitation). This is later multiplied by Cost_EntanglingGate for weighted depth calculation.
        qc.barrier()          

    edges = graph
    bidirectional_edges = edges + [(b, a) for (a, b) in edges]

    cm = CouplingMap(bidirectional_edges)

    layout_pass = SabreLayout(coupling_map=cm, routing_pass=SabreSwap(cm, seed=seed), seed=seed)
    route_pass  = SabreSwap(coupling_map=cm, seed=seed)

    pm = PassManager([
        layout_pass,
        ApplyLayout(),
        route_pass,
    ])

    routed = pm.run(qc)
    tl = routed.layout  # TranspileLayout
    init_map = tl.initial_index_layout()  # list: init_map[logical_index] = physical_index

    def q_index(circ, q):
        return circ.find_bit(q).index

    swaps = []
    for i, (inst, qargs, _) in enumerate(routed.data):
        if inst.name == "swap":
            swaps.append((i, q_index(routed, qargs[0]), q_index(routed, qargs[1])))

    # --- COMPILATION INFO: QUBIT MAPPING AND ROUTING ---
    # print("Initial qubit mapping (logical -> physical):")
    # for v, p in enumerate(init_map):
    #     print(f"  q{v} -> {p}")
    # print("Inserted SWAPs: (instruction_index, physical_a, physical_b)")
    # for s in swaps:
    #     print(" ", s)
    # ---------------------------------------------------

    # invert initial mapping to get physical -> logical
    phys_to_log = [None]*n
    for log, phys in enumerate(init_map):
        phys_to_log[phys] = log

    timeline = []
    for (i, a, b) in swaps:
        phys_to_log[a], phys_to_log[b] = phys_to_log[b], phys_to_log[a]
        timeline.append((i, a, b, phys_to_log.copy()))

    # print("After each SWAP: phys_to_log[phys] = logical")
    for entry in timeline:
        i, a, b, p2l = entry
        # print(f"  after instr {i} swap({a},{b}): {p2l}")

    costs = {"cx": Cost_EntanglingGate, "swap": Cost_Swap}
    Total_wdepth = weighted_depth(routed, costs, ignore_barriers=True, default_cost=0)   #This is the final circuit TOTAL depth in CNOTs
    Swap_Overhead = sum(1 for inst, qargs, cargs in routed.data if inst.name == "swap")  #This is the total overhead in SWAPs due to routing

    return Total_wdepth, Swap_Overhead
import networkx as nx
import numpy as np
import math

def Linear_Graph(n: int) -> nx.Graph:
    """
    Creates a linear graph with `n` nodes.
    This function generates an undirected linear graph (path graph) with `n` nodes using NetworkX. 
    Each node is connected to its immediate predecessor and successor, forming a single line of nodes.
    Parameters:
    n (int): The number of nodes in the graph.
    Returns:
    networkx.Graph: A NetworkX graph object representing the linear graph.
    """
    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
        if i > 0:
            G.add_edge(i-1, i)
    return G


def Circular_Graph(n: int) -> nx.Graph:
    """
    Creates a circular graph with `n` nodes.
    This function generates an undirected circular graph (cycle graph) with `n` nodes using NetworkX.
    Each node is connected to its immediate predecessor and successor, forming a closed loop.
    Parameters:
    n (int): The number of nodes in the graph.
    Returns:
    networkx.Graph: A NetworkX graph object representing the circular graph.
    """
    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
        if i > 0:
            G.add_edge(i-1, i)
    G.add_edge(0, n-1)
    return G


def Square_Graph(n: int) -> nx.Graph:
    """
    Creates a square grid graph with `n` nodes.
    This function generates an undirected square grid graph with `n` nodes using NetworkX.
    The nodes are arranged in a square grid, and each node is connected to its adjacent nodes.
    Parameters:
    n (int): The number of nodes in the graph. It should be a perfect square.
    Returns:
    networkx.Graph: A NetworkX graph object representing the square grid graph.
    """
    GridParam = int(np.floor(np.sqrt(n)))
    G = nx.convert_node_labels_to_integers(nx.grid_2d_graph(GridParam, GridParam))

    for i in range(n-GridParam**2):
        if i < GridParam:
            G.add_node(i+GridParam**2)
            G.add_edge(i+GridParam**2, 3*i+2)
            if i > 0:
                G.add_edge(i+GridParam**2, i+GridParam**2-1)
        else:
            G.add_node(i+GridParam**2)
            G.add_edge(i+GridParam**2, GridParam*2+i-GridParam)
            if i != GridParam:
                G.add_edge(i+GridParam**2, i+GridParam**2-1)
    return G

def Heavy_Hex_Graph_10() -> nx.Graph:
    """
    Creates a heavy-hex graph with 10 nodes.
    """
    G = nx.Graph()
    for i in range(14):
        G.add_node(i)
    G.add_edge(0,1)
    G.add_edge(0,2)
    G.add_edge(0,3)
    G.add_edge(1,4)
    G.add_edge(2,5)
    G.add_edge(3,6)
    G.add_edge(4,7)
    G.add_edge(4,8)
    G.add_edge(8,9)
    return G


def Y_Graph(n=7) -> nx.Graph:
    """
    Creates a Y-shaped graph with 7 nodes.
    """
    G = nx.Graph()
    for i in range(7):
        G.add_node(i)
    G.add_edge(0,1)
    G.add_edge(1,2)
    G.add_edge(2,3)
    G.add_edge(3,4)
    G.add_edge(2,5)
    G.add_edge(5,6)
    return G


def Eight_Graph(n=7)-> nx.Graph:
    """ 
    Creates an eight-shaped graph with 7 nodes.
    """
    G = nx.Graph()
    for i in range(7):
        G.add_node(i)
    G.add_edge(0,1)
    G.add_edge(0,2)
    G.add_edge(2,3)
    G.add_edge(1,3)
    G.add_edge(3,4)
    G.add_edge(3,5)
    G.add_edge(4,6)
    G.add_edge(5,6)
    return G


def pbenzyne_Graph() -> nx.Graph:
    G = nx.Graph()
    for i in range(6):
        G.add_node(i)
    edge_list = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (1,5), (2,4)]
    G.add_edges_from(edge_list)
    return G


def create_hex_triangular_grid(
    n: int,
    relabel: bool = True,
):
    """
    Create a compact finite patch of a triangular/hex lattice with up to 6 neighbors per node.

    The ideal perfect-hex sizes are: N(R) = 1 + 3R(R+1) for radius R.
    For arbitrary n, we take the smallest radius R with N(R) >= n and then
    pick the n most central nodes to keep a compact hex-like shape.

    Returns:
        edges: list[(u,v)] with u < v
        meta: dict with coords, positions, and mappings
    """
    if not isinstance(n, int):
        raise TypeError("n must be an integer.")
    if n < 1:
        raise ValueError("n must be >= 1.")

    # --- hex helpers (axial coords) ---
    def hex_distance(q, r):
        s = -q - r
        return (abs(q) + abs(r) + abs(s)) // 2

    # 6 neighbor directions in axial coords
    dirs = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]

    # minimal radius R s.t. 1 + 3R(R+1) >= n
    R = 0
    while 1 + 3 * R * (R + 1) < n:
        R += 1

    # generate all nodes in the full hex of radius R
    coords = []
    for q in range(-R, R + 1):
        r_min = max(-R, -q - R)
        r_max = min(R, -q + R)
        for r in range(r_min, r_max + 1):
            coords.append((q, r))

    # positions for plotting: equilateral-triangle embedding
    # (this makes neighbor edges look uniform)
    def axial_to_xy(q, r):
        x = q + 0.5 * r
        y = (math.sqrt(3) / 2) * r
        return (x, y)

    # sort by (distance from center, angle) to pick a compact "disk" of size n
    def angle_of(q, r):
        x, y = axial_to_xy(q, r)
        return math.atan2(y, x)

    coords_sorted = sorted(coords, key=lambda qr: (hex_distance(*qr), angle_of(*qr)))
    kept_coords = coords_sorted[:n]
    kept_set = set(kept_coords)

    # assign node ids
    if relabel:
        id_of = {qr: i for i, qr in enumerate(kept_coords)}
    else:
        # if not relabeling, use a stable integer encoding for (q,r)
        # (still unique) but most people prefer relabel=True
        id_of = {qr: (qr[0] + 10_000) * 100_000 + (qr[1] + 10_000) for qr in kept_coords}

    # build edges among kept nodes (6-neighbor connectivity)
    edges = set()
    for (q, r) in kept_coords:
        u = id_of[(q, r)]
        for dq, dr in dirs:
            nbr = (q + dq, r + dr)
            if nbr in kept_set:
                v = id_of[nbr]
                edges.add((u, v) if u < v else (v, u))

    edges = sorted(edges)

    # meta: coords + positions by node id
    node_to_coord = {id_of[qr]: qr for qr in kept_coords}
    pos = {id_of[qr]: axial_to_xy(*qr) for qr in kept_coords}

    meta = {
        "n": n,
        "radius_used": R,
        "ideal_hex_sizes": lambda R: 1 + 3 * R * (R + 1),
        "node_to_axial": node_to_coord,   # node_id -> (q, r)
        "pos": pos,                       # node_id -> (x, y)
        "relabel": relabel,
        "edges_count": len(edges),
    }
    return edges, meta
"""SD-map feature extraction from cached all-network OpenStreetMap snapshots."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import networkx as nx
import numpy as np
import pyproj
import shapely
from shapely.geometry import GeometryCollection, LineString, MultiLineString, Point, box
from shapely.ops import linemerge, unary_union
from shapely.strtree import STRtree


SCHEMA_VERSION = "sdmap_smerf_points_v2"
ONEWAY_YES = {"yes", "true", "1"}
ONEWAY_REV = {"-1", "reverse"}
IMPLIED_ONEWAY_HW = {"motorway", "motorway_link", "trunk_link"}

# Road category ids (the one-hot `categories` of the feature cache).
CATEGORY2ID = {
    "road": 0,
    "cross_walk": 1,
    "side_walk": 1,
    "pedestrian": 1,
    "truck_road": 2,
    "highway": 3,
    "residential": 4,
    "service": 5,
    "bus_way": 6,
    "other": 7,
}
NUM_CATEGORIES = max(CATEGORY2ID.values()) + 1

# OSM highway tag groups per road category.
HIGHWAY_SETS = {
    "truck_road": ["motorway", "trunk", "motorway_link", "trunk_link"],
    "highway": ["primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link"],
    "residential": ["residential", "living_street"],
    "service": ["service"],
    "pedestrian": ["pedestrian", "footway", "path", "steps"],
    "road": ["road"],
    "bus_way": ["busway", "bus_guideway"],
}
HIGHWAY_TO_CATEGORY = {
    highway: category for category, highways in HIGHWAY_SETS.items() for highway in highways
}

# UTM zone per NAVSIM/nuPlan map location: same frame as ego2global_translation.
CITY_EPSG = {
    "us-ma-boston": 32619,
    "us-pa-pittsburgh-hazelwood": 32617,
    "us-nv-las-vegas-strip": 32611,
    "sg-one-north": 32648,
}


def empty_sd_map(num_points: int) -> Dict[str, object]:
    return {
        "polylines": np.zeros((0, int(num_points), 2), dtype=np.float32),
        "categories": np.zeros((0, NUM_CATEGORIES), dtype=np.float32),
        "seg_keys": np.zeros((0, int(num_points)), dtype=np.int64),
    }


_M64 = (1 << 64) - 1


def sd_segment_key(u_node: int, v_node: int) -> int:
    """Signed int64 key of the directed raw OSM segment u -> v (splitmix64 of the node pair). Shared by the
    SD-map points and the SD route so the two can be joined by id."""
    z = (int(u_node) * 0x9E3779B97F4A7C15 + int(v_node)) & _M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    z ^= z >> 31
    return z - (1 << 64) if z >= (1 << 63) else z


def _as_highway_list(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


def _oneway(tags: Dict[str, object]) -> int:
    value = str(tags.get("oneway", "")).lower()
    if value in ONEWAY_YES:
        return 1
    if value in ONEWAY_REV:
        return -1
    if value in ("no", "false", "0"):
        return 0
    if tags.get("junction") in ("roundabout", "circular"):
        return 1
    highways = set(_as_highway_list(tags.get("highway")))
    if highways & IMPLIED_ONEWAY_HW:
        return 1
    return 0


def _line_parts(geometry) -> List[LineString]:
    if geometry.is_empty:
        return []
    if isinstance(geometry, LineString):
        return [geometry]
    if isinstance(geometry, MultiLineString):
        return list(geometry.geoms)
    if isinstance(geometry, GeometryCollection):
        lines = [g for g in geometry.geoms if isinstance(g, (LineString, MultiLineString))]
        if not lines:
            return []
        merged = linemerge(unary_union(lines))
        return _line_parts(merged)
    return []


def _localize_points(points: np.ndarray, ego_pose: np.ndarray) -> np.ndarray:
    delta = points[:, :2] - np.asarray(ego_pose[:2], dtype=np.float64)
    yaw = float(ego_pose[2])
    c, s = np.cos(yaw), np.sin(yaw)
    out = np.empty_like(delta, dtype=np.float64)
    out[:, 0] = c * delta[:, 0] + s * delta[:, 1]
    out[:, 1] = -s * delta[:, 0] + c * delta[:, 1]
    return out


def _sample_line(line: LineString, num_points: int) -> np.ndarray:
    distances = np.linspace(0.0, line.length, int(num_points))
    return np.asarray([line.interpolate(d).coords[0] for d in distances], dtype=np.float32)


def _unique_attr(values: List[object]):
    flattened = []
    for value in values:
        if isinstance(value, list):
            flattened.extend(value)
        else:
            flattened.append(value)
    if len(flattened) == 1:
        return flattened[0]
    unique = []
    for value in flattened:
        if value not in unique:
            unique.append(value)
    return unique[0] if len(unique) == 1 else unique


def _is_endpoint(graph: nx.MultiDiGraph, node: int) -> bool:
    neighbors = set(list(graph.predecessors(node)) + list(graph.successors(node)))
    n_neighbors = len(neighbors)
    degree = graph.degree(node)
    if node in neighbors:
        return True
    if graph.out_degree(node) == 0 or graph.in_degree(node) == 0:
        return True
    if not (n_neighbors == 2 and (degree == 2 or degree == 4)):
        return True
    return False


def _build_path(
    graph: nx.MultiDiGraph,
    endpoint: int,
    endpoint_successor: int,
    endpoints: set,
) -> List[int]:
    path = [endpoint, endpoint_successor]
    for successor in graph.successors(endpoint_successor):
        if successor in path:
            continue
        path.append(successor)
        while successor not in endpoints:
            successors = [node for node in graph.successors(successor) if node not in path]
            if len(successors) == 1:
                successor = successors[0]
                path.append(successor)
            elif len(successors) == 0:
                return path + [endpoint] if endpoint in graph.successors(successor) else path
            else:
                return path
        return path
    return path


def _paths_to_simplify(graph: nx.MultiDiGraph):
    endpoints = {node for node in graph.nodes if _is_endpoint(graph, node)}
    for endpoint in endpoints:
        for successor in graph.successors(endpoint):
            if successor not in endpoints:
                yield _build_path(graph, endpoint, successor, endpoints)


def _remove_rings(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    graph = graph.copy()
    ring_nodes = set()
    for component in nx.weakly_connected_components(graph):
        if not any(_is_endpoint(graph, node) for node in component):
            ring_nodes.update(component)
    graph.remove_nodes_from(ring_nodes)
    return graph


def _simplify_graph(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Small local port of OSMnx 1.5.1 simplify_graph for offline snapshots.

    Adapted from OSMnx, copyright Geoff Boeing, MIT License (OSMNX_LICENSE in this directory).
    """
    simplified = graph.copy()
    nodes_to_remove = []
    edges_to_add = []

    for path in _paths_to_simplify(simplified):
        path_attributes = {}
        for u_node, v_node in zip(path[:-1], path[1:]):
            edge_data = list(simplified.get_edge_data(u_node, v_node).values())[0]
            for attr, value in edge_data.items():
                path_attributes.setdefault(attr, []).append(value)

        for attr, values in list(path_attributes.items()):
            if attr == "length":
                path_attributes[attr] = float(sum(values))
            else:
                path_attributes[attr] = _unique_attr(values)

        path_attributes["geometry"] = LineString(
            [(simplified.nodes[node]["x"], simplified.nodes[node]["y"]) for node in path]
        )
        path_attributes["nodes"] = tuple(path)   # raw OSM node ids along the geometry vertices
        nodes_to_remove.extend(path[1:-1])
        edges_to_add.append((path[0], path[-1], path_attributes))

    for u_node, v_node, attr_dict in edges_to_add:
        simplified.add_edge(u_node, v_node, **attr_dict)
    simplified.remove_nodes_from(set(nodes_to_remove))
    simplified = _remove_rings(simplified)
    simplified.graph["simplified"] = True
    return simplified


def _asset_digest(asset_dir: Path) -> str:
    files = tuple(
        (str(path), path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(Path(asset_dir).glob("osm_raw_*.json"))
    )
    return _asset_digest_for_fingerprint(files)


def _asset_file_fingerprint(asset_dir: Path, city: str) -> Tuple[str, int, int]:
    path = Path(asset_dir) / f"osm_raw_{city}.json"
    if not path.exists():
        return (str(path), -1, -1)
    stat = path.stat()
    return (str(path), stat.st_size, stat.st_mtime_ns)


@functools.lru_cache(maxsize=16)
def _asset_digest_for_fingerprint(files: Tuple[Tuple[str, int, int], ...]) -> str:
    if not files:
        return "noassets"
    digest = hashlib.sha256()
    for path_str, size, _mtime_ns in files:
        path = Path(path_str)
        digest.update(path.name.encode("utf-8"))
        digest.update(str(size).encode("ascii"))
        with path.open("rb") as fp:
            while True:
                block = fp.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
    return digest.hexdigest()[:12]


def sd_map_cache_suffix(asset_dir: str, num_points: int, pc_range: Tuple[float, float, float, float]) -> str:
    range_token = "_".join(f"{value:g}" for value in pc_range)
    suffix = f"{SCHEMA_VERSION}_p{int(num_points)}_roi{range_token}_sha{_asset_digest(Path(asset_dir))}"
    return suffix + "_seg"


class SDMapGraph:
    """All-network OSM polylines in city UTM coordinates with their road categories."""

    def __init__(self, city: str, asset_dir: Path):
        if city not in CITY_EPSG:
            raise KeyError(f"no SD-map EPSG for city={city!r}; known cities={sorted(CITY_EPSG)}")

        self.city = city
        asset_path = Path(asset_dir) / f"osm_raw_{city}.json"
        if not asset_path.is_file():
            raise FileNotFoundError(
                f"missing the all-network OSM asset {asset_path} (osm_raw_<city>.json under sd_map_dir)"
            )

        with asset_path.open("r") as fp:
            elements = json.load(fp)["elements"]

        transformer = pyproj.Transformer.from_crs(
            "EPSG:4326", f"EPSG:{CITY_EPSG[city]}", always_xy=True
        )
        nodes = {e["id"]: e for e in elements if e.get("type") == "node"}
        node_ids = np.fromiter(nodes.keys(), dtype=np.int64, count=len(nodes))
        lon = np.asarray([nodes[int(node_id)]["lon"] for node_id in node_ids], dtype=np.float64)
        lat = np.asarray([nodes[int(node_id)]["lat"] for node_id in node_ids], dtype=np.float64)
        x, y = transformer.transform(lon, lat)
        xy = {int(node_id): np.asarray([px, py], dtype=np.float64) for node_id, px, py in zip(node_ids, x, y)}

        ways = [
            e for e in elements
            if e.get("type") == "way" and len(e.get("nodes", [])) >= 2 and "highway" in e.get("tags", {})
        ]
        ways = [w for w in ways if all(node_id in xy for node_id in w["nodes"])]

        raw_graph = nx.MultiDiGraph(crs=f"EPSG:{CITY_EPSG[city]}")
        for node_id, point in xy.items():
            raw_graph.add_node(node_id, x=float(point[0]), y=float(point[1]))
        for way in ways:
            node_ids_for_way = way["nodes"]
            tags = way.get("tags", {})
            oneway = _oneway(tags)
            for u_node, v_node in zip(node_ids_for_way[:-1], node_ids_for_way[1:]):
                points = np.asarray([xy[u_node], xy[v_node]], dtype=np.float64)
                line = LineString(points)
                if line.length <= 0.0:
                    continue
                attr = {
                    "osmid": way["id"],
                    "highway": tags.get("highway"),
                    "geometry": line,
                    "length": float(line.length),
                    "nodes": (u_node, v_node),
                }
                if oneway >= 0:
                    raw_graph.add_edge(u_node, v_node, **attr)
                if oneway <= 0:
                    rev_attr = dict(attr)
                    rev_attr["geometry"] = LineString(points[::-1])
                    rev_attr["nodes"] = (v_node, u_node)
                    raw_graph.add_edge(v_node, u_node, **rev_attr)

        graph = _simplify_graph(raw_graph)

        self.asset_sha256 = hashlib.sha256(asset_path.read_bytes()).hexdigest()
        self.lines: List[LineString] = []
        self.categories: List[str] = []
        self.seg_keys: List[np.ndarray] = []   # per line: key of each raw segment between consecutive vertices
        for u_node, v_node, data in graph.edges(data=True):
            line = data["geometry"]
            if line.length <= 0.0:
                continue
            nodes = data.get("nodes", (u_node, v_node))
            keys = np.asarray([sd_segment_key(a, b) for a, b in zip(nodes[:-1], nodes[1:])], dtype=np.int64)
            assert len(nodes) == len(line.coords), "SD line vertices must be its raw node path"
            for category in self._categories_for_way({"highway": data.get("highway")}):
                self.lines.append(line)
                self.categories.append(category)
                self.seg_keys.append(keys)

        self.tree = STRtree(self.lines) if self.lines else None
        self._line_id_to_index = {id(line): idx for idx, line in enumerate(self.lines)}

    @staticmethod
    def _categories_for_way(tags: Dict[str, object]) -> List[str]:
        mapped = []
        for highway in _as_highway_list(tags.get("highway")):
            mapped.append(HIGHWAY_TO_CATEGORY.get(highway, "other"))
        if not mapped:
            mapped.append("other")
        return mapped

    def crop(self, ego_pose: np.ndarray, pc_range: Tuple[float, float, float, float], num_points: int) -> Dict[str, object]:
        """Polylines within pc_range of ego_pose, in the ego frame: polylines (N, P, 2), categories (N, C) one-hot,
        seg_keys (N, P) int64 (sd_segment_key of the raw OSM segment under each sampled point)."""
        if self.tree is None:
            return empty_sd_map(num_points)

        local_patch = box(pc_range[0], pc_range[1], pc_range[2], pc_range[3])
        radius = float(np.hypot(pc_range[2] - pc_range[0], pc_range[3] - pc_range[1]))
        query = Point(float(ego_pose[0]), float(ego_pose[1])).buffer(radius)

        polylines = []
        categories = []
        keys = []
        for item in np.atleast_1d(self.tree.query(query)):
            idx = int(item) if isinstance(item, (int, np.integer)) else self._line_id_to_index[id(item)]
            local_points = _localize_points(np.asarray(self.lines[idx].coords), ego_pose)
            local_line = LineString(local_points)
            vertex_s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(local_points, axis=0).T))]
            for part in _line_parts(local_line.intersection(local_patch)):
                if part.length <= 0.0:
                    continue
                sampled = _sample_line(part, num_points)
                polylines.append(sampled)
                onehot = np.zeros((NUM_CATEGORIES,), dtype=np.float32)
                onehot[CATEGORY2ID[self.categories[idx]]] = 1.0
                categories.append(onehot)
                s = shapely.line_locate_point(local_line, shapely.points(sampled.astype(np.float64)))
                seg = np.clip(np.searchsorted(vertex_s, s, side="right") - 1, 0, len(vertex_s) - 2)
                keys.append(self.seg_keys[idx][seg])

        if not polylines:
            return empty_sd_map(num_points)
        return {
            "polylines": np.stack(polylines, axis=0).astype(np.float32),
            "categories": np.stack(categories, axis=0).astype(np.float32),
            "seg_keys": np.stack(keys, axis=0).astype(np.int64),
        }


@functools.lru_cache(maxsize=16)
def _get_graph_cached(city: str, asset_dir: str, fingerprint: Tuple[str, int, int]) -> SDMapGraph:
    del fingerprint
    return SDMapGraph(city, Path(asset_dir))


def _get_graph(city: str, asset_dir: str) -> SDMapGraph:
    asset_root = Path(asset_dir)
    return _get_graph_cached(city, str(asset_root), _asset_file_fingerprint(asset_root, city))


def build_sd_map_frames(
    city: str,
    global_ego_poses: Iterable[np.ndarray],
    frame_indices: Iterable[int],
    asset_dir: str,
    num_points: int,
    pc_range: Tuple[float, float, float, float],
) -> List[Dict[str, object]]:
    """Build per-input-frame SD-map crops without using route, GT, or future data."""
    poses = list(global_ego_poses)
    graph = _get_graph(str(city), str(Path(asset_dir)))
    frames = []
    for frame_idx in frame_indices:
        frames.append(graph.crop(np.asarray(poses[frame_idx], dtype=np.float64), pc_range, int(num_points)))
    return frames

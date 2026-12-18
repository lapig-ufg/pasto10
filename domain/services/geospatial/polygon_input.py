"""Polygons provided by the user (GeoJSON text or file).

``parse_geojson`` accepts a GeoJSON ``Feature``, ``FeatureCollection`` or bare
geometry in WGS84 lon/lat, repairs it, enforces size limits and returns a
``PropertyCandidate`` with origin ``user_polygon`` (or the origin the caller
asks for). Raw geospatial documents (shapefile .zip/.rar, KMZ, KML) are
converted first by ``geofile.parse_geofile``.

The input is hostile by default and defended in layers: (1) limits on bytes, features, rings and vertices, checked on the
raw JSON before any geometry is built, with finite lon/lat coordinates required; (2) invalid polygons with more than
``MAX_REPAIR_VERTICES`` vertices in total are refused instead of repaired (``make_valid`` can take minutes on large
self-intersecting input); (3) all shapely work runs in a child process (``polygon_guard.py``) killed after
``GUARD_TIMEOUT_SECONDS``, because GEOS cannot be interrupted from a thread.
"""

import json
import math
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional, Union

from semente.property_sources import GeometryOrigin, PropertyCandidate

MAX_AREA_HA_ENV = "PASTO10_MAX_POLYGON_HA"
MAX_VERTICES_ENV = "PASTO10_MAX_POLYGON_VERTICES"
DEFAULT_MAX_AREA_HA = 50_000.0
DEFAULT_MAX_VERTICES = 2_000
MIN_AREA_HA = 0.01
MAX_BYTES = 1_000_000
MAX_FEATURES = 20
MAX_RINGS = 50
MAX_DEPTH = 16
MAX_REPAIR_VERTICES = 100
SIMPLIFY_METERS = 5.0
GUARD_TIMEOUT_SECONDS = 3.0
GUARD_CONCURRENCY_ENV = "PASTO10_GUARD_CONCURRENCY"
DEFAULT_GUARD_CONCURRENCY = 3
GUARD_SCRIPT = Path(__file__).with_name("polygon_guard.py")


def _guard_concurrency() -> int:
    """Maximum simultaneous guard processes (``PASTO10_GUARD_CONCURRENCY`` when a valid positive integer, else 3)."""
    try:
        value = int(os.getenv(GUARD_CONCURRENCY_ENV) or DEFAULT_GUARD_CONCURRENCY)
    except ValueError:
        return DEFAULT_GUARD_CONCURRENCY
    return value if value > 0 else DEFAULT_GUARD_CONCURRENCY


_GUARD_SLOTS = threading.BoundedSemaphore(_guard_concurrency())


class InvalidPolygon(Exception):
    """The user polygon cannot be used.

    Attributes:
        kind (str): ``invalid_json``, ``not_polygon``, ``invalid_geometry``, ``invalid_coordinates``,
            ``too_large`` (area), ``too_small``, ``too_many_vertices``, ``too_many_features``, ``too_many_rings``,
            ``too_complex`` (invalid and large, or the guard timed out) or ``file_too_large``.
    """

    def __init__(self, kind: str, message: str = ""):
        """Creates the error.

        Args:
            kind (str): Failure kind (see the class docstring).
            message (str): Description for the logs.
        """
        super().__init__(message or kind)
        self.kind = kind


def max_polygon_ha() -> float:
    """Returns the effective area limit in hectares (``PASTO10_MAX_POLYGON_HA`` when it is a valid positive number, else 50 000)."""
    try:
        value = float(os.getenv(MAX_AREA_HA_ENV) or DEFAULT_MAX_AREA_HA)
    except ValueError:
        return DEFAULT_MAX_AREA_HA
    return value if value > 0 else DEFAULT_MAX_AREA_HA


def max_polygon_vertices() -> int:
    """Returns the effective vertex limit (``PASTO10_MAX_POLYGON_VERTICES`` when a valid positive integer, else 2 000)."""
    try:
        value = int(os.getenv(MAX_VERTICES_ENV) or DEFAULT_MAX_VERTICES)
    except ValueError:
        return DEFAULT_MAX_VERTICES
    return value if value > 0 else DEFAULT_MAX_VERTICES


def _expand(geometry: object) -> list[dict]:
    """Returns the polygonal members of one raw geometry, expanding a ``GeometryCollection`` (one level, at most ``MAX_FEATURES``).

    Args:
        geometry (object): A raw GeoJSON geometry mapping (anything else yields no geometries).

    Returns:
        list[dict]: The geometry itself, or the Polygon/MultiPolygon members of a collection.

    Raises:
        InvalidPolygon: ``too_many_features`` when a collection has more than ``MAX_FEATURES`` members.
    """
    if not isinstance(geometry, dict):
        return []
    if geometry.get("type") == "GeometryCollection":
        members = geometry.get("geometries", [])
        if not isinstance(members, list):
            return []
        if len(members) > MAX_FEATURES:
            raise InvalidPolygon("too_many_features", f"{len(members)} geometries > {MAX_FEATURES}")
        return [member for member in members if isinstance(member, dict) and member.get("type") in ("Polygon", "MultiPolygon")]
    return [geometry]


def _geometries(data: dict) -> list[dict]:
    """Collects the geometries of a GeoJSON Feature, FeatureCollection, GeometryCollection or geometry (at most ``MAX_FEATURES`` features).

    A ``GeometryCollection`` is expanded to its polygonal members wherever it appears (top level, or as the geometry of a
    Feature).

    Args:
        data (dict): The parsed GeoJSON document.

    Returns:
        list[dict]: Raw geometries.

    Raises:
        InvalidPolygon: ``too_many_features`` when features or collection members exceed ``MAX_FEATURES``.
    """
    kind = data.get("type")
    if kind == "FeatureCollection":
        features = data.get("features", [])
        if not isinstance(features, list):
            return []
        if len(features) > MAX_FEATURES:
            raise InvalidPolygon("too_many_features", f"{len(features)} features > {MAX_FEATURES}")
        found = []
        for feature in features:
            if isinstance(feature, dict) and feature.get("geometry"):
                found.extend(_expand(feature["geometry"]))
        return found
    if kind == "Feature":
        return _expand(data["geometry"]) if data.get("geometry") else []
    return _expand(data) if kind else []


def _check_position(position: list) -> None:
    """Requires a position to be finite numbers inside the lon/lat ranges (booleans, NaN and infinities are refused)."""
    if len(position) < 2 or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in position[:2]):
        raise InvalidPolygon("invalid_coordinates", "positions must be finite numbers")
    if not (-180 <= position[0] <= 180 and -90 <= position[1] <= 90):
        raise InvalidPolygon("invalid_coordinates", "coordinates must be lon/lat degrees")


def raw_vertex_count(geometries: list, limit: Optional[int] = None) -> int:
    """Scans raw GeoJSON geometries without building any geometry object, enforcing the cheap limits.

    Iterative (no recursion), with bounded nesting. Counts the positions of all geometries together, the rings of each
    polygon, and checks that every position is a pair of finite numbers within the lon/lat ranges. It stops as soon as
    the vertex ``limit`` is exceeded, so a hostile document costs almost nothing before it is rejected.

    Args:
        geometries (list): GeoJSON geometry mappings (any type).
        limit (int, optional): Vertex limit; defaults to ``max_polygon_vertices()``.

    Returns:
        int: The number of positions found (greater than ``limit`` when the limit was exceeded).

    Raises:
        InvalidPolygon: ``too_many_rings`` (more than ``MAX_RINGS`` rings in a polygon) or ``invalid_coordinates``
        (non-finite, out-of-range or malformed positions, or nesting deeper than ``MAX_DEPTH``).
    """
    limit = limit if limit is not None else max_polygon_vertices()
    total = 0
    stack = []
    for geometry in geometries:
        if not isinstance(geometry, dict):
            continue
        coordinates = geometry.get("coordinates")
        kind = geometry.get("type")
        if kind == "Polygon" and isinstance(coordinates, list):
            if len(coordinates) > MAX_RINGS:
                raise InvalidPolygon("too_many_rings", f"{len(coordinates)} rings > {MAX_RINGS}")
        elif kind == "MultiPolygon" and isinstance(coordinates, list):
            for polygon in coordinates:
                if isinstance(polygon, list) and len(polygon) > MAX_RINGS:
                    raise InvalidPolygon("too_many_rings", f"{len(polygon)} rings > {MAX_RINGS}")
        stack.append((coordinates, 0))
    while stack:
        item, depth = stack.pop()
        if not isinstance(item, list):
            continue
        if depth > MAX_DEPTH:
            raise InvalidPolygon("invalid_coordinates", "coordinates nested too deeply")
        if item and not isinstance(item[0], list):
            _check_position(item)
            total += 1
            if total > limit:
                return total
        else:
            stack.extend((child, depth + 1) for child in item)
    return total


def _reject_constant(name: str):
    """``json.loads`` hook: NaN and Infinity are not valid JSON numbers for coordinates."""
    raise ValueError(f"non-finite number {name}")


def _run_guard(
    geometries: list,
    limit_ha: float,
    max_repair_vertices: Optional[int] = None,
    timeout_seconds: Optional[float] = None,
) -> dict:
    """Runs ``polygon_guard.py`` in a child process with a hard timeout and returns its answer.

    Args:
        geometries (list): Raw GeoJSON geometries (already counted and range-checked).
        limit_ha (float): Area limit in hectares.
        max_repair_vertices (int, optional): Total vertex budget for repairing invalid parts (larger for geofiles);
            defaults to the module constant, read at call time.
        timeout_seconds (float, optional): Hard timeout of the child process; defaults to the module constant, read
            at call time.

    Returns:
        dict: The guard's ``{"ok": ...}`` answer; ``too_complex`` when it did not finish within ``timeout_seconds``
        (the child is killed), ``invalid_geometry`` when it crashed or printed invalid JSON. At most ``PASTO10_GUARD_CONCURRENCY``
        (default 3) guards run at once; others wait for a slot. The child runs with ``-I`` so the package directory is
        not put on its ``sys.path``.
    """
    request = {
        "geometries": geometries, "max_area_ha": limit_ha, "min_area_ha": MIN_AREA_HA, "simplify_m": SIMPLIFY_METERS,
        "max_repair_vertices": MAX_REPAIR_VERTICES if max_repair_vertices is None else max_repair_vertices,
    }
    try:
        with _GUARD_SLOTS:
            done = subprocess.run(
                [sys.executable, "-I", str(GUARD_SCRIPT)], input=json.dumps(request), capture_output=True, text=True,
                timeout=GUARD_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds,
            )
        return json.loads(done.stdout, parse_constant=_reject_constant)
    except subprocess.TimeoutExpired:
        return {"ok": False, "kind": "too_complex"}
    except (ValueError, TypeError, OSError):
        return {"ok": False, "kind": "invalid_geometry"}


def parse_geojson(
    content: Union[str, bytes],
    max_area_ha: Optional[float] = None,
    *,
    max_bytes: int = MAX_BYTES,
    max_vertices: Optional[int] = None,
    max_repair_vertices: Optional[int] = None,
    timeout_seconds: Optional[float] = None,
    origin: GeometryOrigin = GeometryOrigin.USER_POLYGON,
    candidate_id: str = "user-polygon",
    name: Optional[str] = None,
    attributes: Optional[dict] = None,
) -> PropertyCandidate:
    """Turns GeoJSON into a user-polygon candidate.

    Defends the app in layers (see the module docstring): the document may not exceed ``max_bytes`` (UTF-8 bytes), at
    most ``MAX_FEATURES`` features and ``MAX_RINGS`` rings per polygon, and ``max_vertices`` positions (all features
    together), all checked on the raw JSON; coordinates must be finite lon/lat numbers; an invalid polygon with
    more than ``max_repair_vertices`` vertices is refused; and the shapely work runs in a child process killed after
    ``timeout_seconds``. Invalid small rings are repaired and the geometry is simplified to about 5 m. Several
    polygonal features (FeatureCollection or GeometryCollection) become one MultiPolygon, their union, exactly like a
    geofile; the area and vertex limits apply to the total.

    Args:
        content (str | bytes): GeoJSON text (Feature, FeatureCollection or geometry).
        max_area_ha (float, optional): Area limit in hectares; defaults to ``max_polygon_ha()``.
        max_bytes (int): Size limit of the content in bytes (defaults to the pasted-polygon limit).
        max_vertices (int, optional): Vertex limit; defaults to ``max_polygon_vertices()``.
        max_repair_vertices (int, optional): Total vertex budget for repairing invalid parts; defaults to
            ``MAX_REPAIR_VERTICES``.
        timeout_seconds (float, optional): Hard timeout of the guard child process; defaults to
            ``GUARD_TIMEOUT_SECONDS``.
        origin (GeometryOrigin): Origin stored in the candidate (and its feature type).
        candidate_id (str): Stable candidate identifier.
        name (str, optional): Display name of the candidate (for example the uploaded file stem).
        attributes (dict, optional): Extra source attributes of the candidate.

    Returns:
        PropertyCandidate: Candidate with the requested origin, source ``user`` and no distance.

    Raises:
        InvalidPolygon: If the content is too large or complex, is not valid JSON/GeoJSON, has no polygon, has
        non-finite or out-of-range coordinates, or exceeds the area or vertex limits (``kind`` tells which).
    """
    limit = max_area_ha or max_polygon_ha()
    vertex_limit = max_vertices if max_vertices is not None else max_polygon_vertices()
    size = len(content.encode("utf-8")) if isinstance(content, str) else len(content)
    if size > max_bytes:
        raise InvalidPolygon("file_too_large", f"{size} bytes > {max_bytes}")
    try:
        data = json.loads(content, parse_constant=_reject_constant)
        geometries = _geometries(data) if isinstance(data, dict) else []
        vertices = raw_vertex_count(geometries, vertex_limit)
    except InvalidPolygon:
        raise
    except (ValueError, TypeError, RecursionError) as error:
        raise InvalidPolygon("invalid_json", str(error)) from error
    if vertices > vertex_limit:
        raise InvalidPolygon("too_many_vertices", f"more than {vertex_limit} vertices")
    if not any(isinstance(geometry, dict) and geometry.get("type") in ("Polygon", "MultiPolygon") for geometry in geometries):
        raise InvalidPolygon("not_polygon" if geometries else "invalid_json", "no polygon found")
    answer = _run_guard(geometries, limit, max_repair_vertices=max_repair_vertices, timeout_seconds=timeout_seconds)
    if not answer.get("ok"):
        raise InvalidPolygon(answer.get("kind", "invalid_geometry"), f"guard: {answer.get('kind')}")
    return PropertyCandidate(
        candidate_id=candidate_id, name=name, origin=origin, source="user", geometry=answer["geometry"],
        area_ha=round(answer["area_ha"], 2), distance_m=None, attributes=attributes or {}, warnings=[],
    )

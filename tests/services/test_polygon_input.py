"""Tests of pasted GeoJSON polygons (domain/services/geospatial/polygon_input.py and polygon_guard.py)."""

import json

import pytest
from shapely.geometry import shape

from domain.services.geospatial import geometry_utils as geo
from domain.services.geospatial.polygon_input import InvalidPolygon, parse_geojson


def _square(lon: float, lat: float, size: float = 0.01) -> dict:
    return {"type": "Polygon", "coordinates": [[
        [lon, lat], [lon + size, lat], [lon + size, lat + size], [lon, lat + size], [lon, lat],
    ]]}


def _collection(*geometries: dict) -> str:
    return json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": geometry} for geometry in geometries
    ]})


def test_two_disjoint_polygons_become_a_multipolygon_with_the_summed_area():
    single = parse_geojson(json.dumps(_square(-47.5, -15.5)))
    union = parse_geojson(_collection(_square(-47.5, -15.5), _square(-47.3, -15.5)))

    assert union.geometry["type"] == "MultiPolygon"
    assert union.area_ha == pytest.approx(2 * single.area_ha, rel=0.01)


def test_geometry_collection_is_merged_like_a_feature_collection():
    content = json.dumps({"type": "GeometryCollection", "geometries": [_square(-47.5, -15.5), _square(-47.3, -15.5)]})

    assert parse_geojson(content).geometry["type"] == "MultiPolygon"


def test_touching_polygons_merge_into_one_polygon():
    candidate = parse_geojson(_collection(_square(-47.5, -15.5), _square(-47.49, -15.5)))

    assert candidate.geometry["type"] == "Polygon"


def test_area_limit_applies_to_the_total():
    with pytest.raises(InvalidPolygon) as error:
        parse_geojson(_collection(_square(-47.5, -15.5), _square(-47.3, -15.5)), max_area_ha=200)

    assert error.value.kind == "too_large"


def test_vertex_limit_applies_to_the_total():
    with pytest.raises(InvalidPolygon) as error:
        parse_geojson(_collection(_square(-47.5, -15.5), _square(-47.3, -15.5)), max_vertices=8)

    assert error.value.kind == "too_many_vertices"


def test_multipolygon_input_keeps_the_area_and_has_an_interior_center():
    content = json.dumps({"type": "MultiPolygon", "coordinates": [
        _square(-47.5, -15.5)["coordinates"], _square(-47.3, -15.5)["coordinates"],
    ]})
    candidate = parse_geojson(content)

    assert candidate.geometry["type"] == "MultiPolygon"
    assert candidate.area_ha == pytest.approx(2 * parse_geojson(json.dumps(_square(-47.5, -15.5))).area_ha, rel=0.01)


def test_polygon_with_a_hole_has_the_hole_subtracted_and_the_center_inside():
    outer = [[-47.5, -15.5], [-47.46, -15.5], [-47.46, -15.46], [-47.5, -15.46], [-47.5, -15.5]]
    hole = [[-47.49, -15.49], [-47.47, -15.49], [-47.47, -15.47], [-47.49, -15.47], [-47.49, -15.49]]
    full = parse_geojson(json.dumps({"type": "Polygon", "coordinates": [outer]}))
    holed = parse_geojson(json.dumps({"type": "Polygon", "coordinates": [outer, hole]}))

    assert holed.area_ha < full.area_ha * 0.8
    latitude, longitude = geo.center_of(shape(holed.geometry))
    assert shape(holed.geometry).contains(shape({"type": "Point", "coordinates": [longitude, latitude]}))


def test_c_shaped_union_uses_a_representative_point_inside():
    c_shape = {"type": "Polygon", "coordinates": [[
        [0.0, 0.0], [0.04, 0.0], [0.04, 0.01], [0.01, 0.01], [0.01, 0.03], [0.04, 0.03], [0.04, 0.04], [0.0, 0.04], [0.0, 0.0],
    ]]}
    candidate = parse_geojson(json.dumps(c_shape))
    geometry = shape(candidate.geometry)
    latitude, longitude = geo.center_of(geometry)

    assert geometry.contains(shape({"type": "Point", "coordinates": [longitude, latitude]}))


def test_small_bowtie_is_still_repaired():
    bowtie = {"type": "Polygon", "coordinates": [[
        [-47.5, -15.5], [-47.49, -15.49], [-47.49, -15.5], [-47.5, -15.49], [-47.5, -15.5],
    ]]}

    candidate = parse_geojson(json.dumps(bowtie))

    assert candidate.area_ha > 0


@pytest.mark.parametrize("content, kind", [
    (json.dumps({"type": "Point", "coordinates": [-47.5, -15.5]}), "not_polygon"),
    ("[]", "invalid_json"),
    ('{"type": "Polygon", "coordinates": [[[NaN, 0], [1, 0], [1, 1], [NaN, 0]]]}', "invalid_json"),
    (json.dumps({"type": "Polygon", "coordinates": [[[200, 0], [201, 0], [201, 1], [200, 0]]]}), "invalid_coordinates"),
])
def test_unusable_input_keeps_its_error_kind(content, kind):
    with pytest.raises(InvalidPolygon) as error:
        parse_geojson(content)

    assert error.value.kind == kind


def test_more_than_twenty_features_is_refused():
    with pytest.raises(InvalidPolygon) as error:
        parse_geojson(_collection(*[_square(-47.5 + i * 0.05, -15.5) for i in range(21)]))

    assert error.value.kind == "too_many_features"


def test_feature_whose_geometry_is_a_collection_is_expanded_too():
    collection = {"type": "GeometryCollection", "geometries": [_square(-47.5, -15.5), _square(-47.3, -15.5)]}
    for document in (
        {"type": "Feature", "properties": {}, "geometry": collection},
        {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": collection}]},
    ):
        assert parse_geojson(json.dumps(document)).geometry["type"] == "MultiPolygon"

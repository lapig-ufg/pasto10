"""Tests of the buffer registration flow (domain/tools/property_tools.py).

Flow: start_buffer_registration_by_coordinate (pending) -> confirm_registration
(final, or straight to registered when a name is given) -> complete_registration;
cancel_registration aborts at any step. No network (see tests/conftest.py).
"""

import copy
import math

import pytest
from semente.backends.toolkit import StateContext

from domain.schemas.feature import Feature
from domain.tools import property_tools

PNG_SIGNATURE = b"\x89PNG"
JPEG_SIGNATURE = b"\xff\xd8\xff"
INTERNAL_MARKERS = ("Feature ID", "buffer_area")


def _context(**session_state) -> StateContext:
    return StateContext(session_state=session_state)


def _metadata(feature: dict) -> dict:
    return {entry["key"]: entry["value"] for entry in feature["metadata"]}


def _assert_user_facing_summary(text: str, feature_id: str) -> None:
    """The text shows lat/lon, the 300 m radius and the area, and no internal ids."""
    assert "-15.5, -47.5" in text
    assert "300 m" in text
    assert "28.27 ha" in text
    assert feature_id not in text
    for marker in INTERNAL_MARKERS:
        assert marker not in text


def _start(run_context, **kwargs):
    kwargs.setdefault("latitude", -15.5)
    kwargs.setdefault("longitude", -47.5)
    return property_tools.start_buffer_registration_by_coordinate(run_context=run_context, **kwargs)


def _pending_context():
    run_context = _context()
    _start(run_context)
    return run_context


@pytest.mark.parametrize("radius", [0, 49, 1001, 5000, -100])
def test_invalid_radius_keeps_session_state_intact(radius):
    run_context = _context(all_properties={"features": []})

    result = _start(run_context, radius=radius)

    assert "50" in result.content and "1000" in result.content
    assert not result.images
    assert run_context.session_state == {"all_properties": {"features": []}}


@pytest.mark.parametrize(
    "latitude, longitude",
    [(85.1, 0.0), (-89.0, 10.0), (91.0, 0.0), (0.0, 180.5), (0.0, -181.0), (math.nan, 0.0), (0.0, math.inf)],
)
def test_invalid_coordinates_keep_session_state_intact(latitude, longitude):
    run_context = _context()

    result = _start(run_context, latitude=latitude, longitude=longitude)

    expected = property_tools.get_tool_result_text(
        "property_tools", "start_buffer_registration_by_coordinate", "invalid_coordinates",
        latitude=latitude, longitude=longitude, max_latitude=85,
    )
    assert result.content == expected
    assert not result.images
    assert run_context.session_state == {}


def test_valid_radius_creates_pending_candidate_with_png():
    run_context = _context()

    result = _start(run_context, radius=350)

    state = run_context.session_state
    assert state["registration_state"] == "pending"
    assert len(state["candidate_properties"]) == 1
    candidate = state["candidate_properties"][0]
    assert candidate["feature_type"] == "buffer_area"
    metadata = _metadata(candidate)
    assert metadata["radius"] == 350
    assert metadata["center"] == "-15.5, -47.5"
    assert result.images[0].content.startswith(PNG_SIGNATURE)
    assert (result.images[0].format, result.images[0].mime_type) == ("png", "image/png")
    assert "350 m" in result.content


def test_radius_metadata_carries_meter_unit():
    run_context = _context()

    _start(run_context, radius=300)

    radius_entry = next(
        entry for entry in run_context.session_state["candidate_properties"][0]["metadata"]
        if entry["key"] == "radius"
    )
    assert radius_entry["unit"] == "m"
    assert "radius: 300 m" in Feature.model_validate(run_context.session_state["candidate_properties"][0]).describe()


def test_feature_serialized_without_unit_still_validates():
    legacy = {
        "feature_id": "abc", "coords": [], "total_area": 1.0, "feature_type": "buffer_area",
        "metadata": [{"key": "radius", "value": 200}, {"key": "center", "value": "0.0, 0.0"}],
    }

    feature = Feature.model_validate(legacy)

    assert feature.metadata[0].unit is None
    assert "radius: 200," in feature.describe()


def test_confirm_buffer_area_shows_summary_and_radius_choice():
    run_context = _context()

    result = _start(run_context, radius=300)

    feature_id = run_context.session_state["candidate_properties"][0]["feature_id"]
    _assert_user_facing_summary(result.content, feature_id)
    assert (
        "Mention that the radius is 300 m and that they can choose another radius "
        "between 50 and 1000 m (default: 500 m)."
    ) in result.content


def test_default_radius_is_500_and_cited_in_confirmation():
    run_context = _context()

    result = _start(run_context)

    assert _metadata(run_context.session_state["candidate_properties"][0])["radius"] == 500
    assert "500 m" in result.content


@pytest.mark.parametrize("radius", [50, 1000])
def test_radius_bounds_are_inclusive(radius):
    run_context = _context()

    _start(run_context, radius=radius)

    assert run_context.session_state["registration_state"] == "pending"


def test_registration_proceeds_with_basemap_online(online_tiles):
    run_context = _context()

    result = _start(run_context)

    assert run_context.session_state["registration_state"] == "pending"
    assert result.images[0].content.startswith(JPEG_SIGNATURE)
    assert (result.images[0].format, result.images[0].mime_type) == ("jpeg", "image/jpeg")


def test_confirm_without_name_moves_to_final():
    run_context = _context()
    _start(run_context, radius=300)

    result = property_tools.confirm_registration(run_context=run_context)

    assert run_context.session_state["registration_state"] == "final"
    assert len(run_context.session_state["candidate_properties"]) == 1
    assert run_context.session_state.get("all_properties") is None
    feature_id = run_context.session_state["candidate_properties"][0]["feature_id"]
    _assert_user_facing_summary(result.content, feature_id)


def test_confirm_with_name_registers_immediately():
    run_context = _pending_context()
    feature_id = run_context.session_state["candidate_properties"][0]["feature_id"]

    result = property_tools.confirm_registration(run_context=run_context, name="North Paddock")

    assert run_context.session_state["registration_state"] is None
    assert run_context.session_state["candidate_properties"] == []
    registered = run_context.session_state["all_properties"]["features"]
    assert [feature["feature_id"] for feature in registered] == [feature_id]
    assert _metadata(registered[0])["name"] == "North Paddock"
    assert "North Paddock" in result.content


def test_confirm_without_candidate_reports_no_pending_area():
    run_context = _context()

    result = property_tools.confirm_registration(run_context=run_context, name="North Paddock")

    expected = property_tools.get_tool_result_text("property_tools", "confirm_registration", "no_pending_area")
    assert result.content == expected
    assert run_context.session_state.get("all_properties") is None


def test_complete_registration_appends_named_feature_with_stable_id():
    run_context = _context()
    _start(run_context, radius=300)
    property_tools.confirm_registration(run_context=run_context)
    feature_id = run_context.session_state["candidate_properties"][0]["feature_id"]

    result = property_tools.complete_registration(run_context=run_context, name="River Field")

    state = run_context.session_state
    assert state["registration_state"] is None
    assert state["candidate_properties"] == []
    registered = state["all_properties"]["features"]
    assert len(registered) == 1
    assert registered[0]["feature_id"] == feature_id
    assert _metadata(registered[0])["name"] == "River Field"
    assert "River Field" in result.content
    _assert_user_facing_summary(result.content, feature_id)


def test_complete_registration_keeps_previous_registrations():
    run_context = _pending_context()
    property_tools.confirm_registration(run_context=run_context, name="First")
    _start(run_context, latitude=10.0, longitude=20.0)

    property_tools.confirm_registration(run_context=run_context)
    property_tools.complete_registration(run_context=run_context, name="Second")

    names = [_metadata(feature)["name"] for feature in run_context.session_state["all_properties"]["features"]]
    assert names == ["First", "Second"]


def test_complete_registration_without_candidate_reports_no_pending_area():
    run_context = _context()

    result = property_tools.complete_registration(run_context=run_context, name="River Field")

    expected = property_tools.get_tool_result_text("property_tools", "complete_registration", "no_pending_area")
    assert result.content == expected


@pytest.mark.parametrize("tool_name", ["confirm_registration", "complete_registration"])
def test_stale_pending_state_without_candidate_is_reset(tool_name):
    run_context = _context(registration_state="pending", candidate_properties=[])

    result = getattr(property_tools, tool_name)(run_context=run_context, name="River Field")

    expected = property_tools.get_tool_result_text("property_tools", tool_name, "no_pending_area")
    assert result.content == expected
    assert run_context.session_state["registration_state"] is None
    assert run_context.session_state["candidate_properties"] == []


def test_cancel_registration_resets_state_without_touching_registrations():
    registered = {"features": [{"feature_id": "abc", "coords": [], "metadata": [], "total_area": 1.0, "feature_type": "buffer_area"}]}
    run_context = _pending_context()
    run_context.session_state["all_properties"] = registered

    result = property_tools.cancel_registration(run_context=run_context)

    assert run_context.session_state["registration_state"] is None
    assert run_context.session_state["candidate_properties"] == []
    assert run_context.session_state["all_properties"] is registered
    assert result.content


def test_geometry_failure_returns_generic_error_and_keeps_state(monkeypatch, caplog):
    def broken(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(property_tools, "build_buffered_area", broken)
    run_context = _context()

    with caplog.at_level("ERROR"):
        result = _start(run_context)

    expected = property_tools.get_tool_result_text(
        "property_tools", "start_buffer_registration_by_coordinate", "error",
    )
    assert result.content == expected
    assert "boom" not in result.content
    assert "RuntimeError: boom" in caplog.text
    assert run_context.session_state == {}


def test_render_failure_hides_details_from_model_and_keeps_state(monkeypatch, caplog):
    def broken(feature, **kwargs):
        raise RuntimeError("secret-detail")

    monkeypatch.setattr(property_tools, "render_buffer_image", broken)
    run_context = _context(all_properties={"features": []})

    with caplog.at_level("ERROR"):
        result = _start(run_context)

    assert "secret-detail" not in result.content
    assert not result.images
    assert "Traceback" in caplog.text and "secret-detail" in caplog.text
    assert run_context.session_state == {"all_properties": {"features": []}}


def test_confirm_with_invalid_candidate_keeps_state_and_hides_details(caplog):
    run_context = _context(
        registration_state="pending",
        candidate_properties=[{"feature_id": "x", "coords": "not-a-polygon"}],
        all_properties={"features": []},
    )
    before = copy.deepcopy(run_context.session_state)

    with caplog.at_level("ERROR"):
        result = property_tools.confirm_registration(run_context=run_context)

    expected = property_tools.get_tool_result_text("property_tools", "confirm_registration", "error")
    assert result.content == expected
    assert "ValidationError" not in result.content and "not-a-polygon" not in result.content
    assert "ValidationError" in caplog.text
    assert run_context.session_state == before


def test_cancelled_text_mentions_the_cancellation_once_and_continues_with_the_request():
    result = property_tools.cancel_registration(run_context=_pending_context())

    assert "at most once" in result.content and "continue with what the user asked next" in result.content
    assert "repeat the new value back" not in result.content


def test_summarize_feature_without_template_hides_internal_markers(monkeypatch):
    from domain.utils import feature_utils

    run_context = _pending_context()
    feature = Feature.model_validate(run_context.session_state["candidate_properties"][0])
    monkeypatch.setattr(feature_utils, "get_agent_config", lambda name: {})

    summary = feature_utils.summarize_feature(feature)

    assert feature.id not in summary
    for marker in INTERNAL_MARKERS:
        assert marker not in summary
    assert f"{feature.total_area} ha" in summary


def test_summarize_feature_without_center_or_radius_hides_internal_markers():
    from domain.utils import feature_utils

    run_context = _pending_context()
    data = copy.deepcopy(run_context.session_state["candidate_properties"][0])
    data["metadata"] = [entry for entry in data["metadata"] if entry["key"] not in ("center", "radius")]
    feature = Feature.model_validate(data)

    summary = feature_utils.summarize_feature(feature)

    assert feature.id not in summary
    for marker in INTERNAL_MARKERS:
        assert marker not in summary
    assert summary == f"approximate circular area (not a real property boundary) · {feature.total_area} ha"


@pytest.mark.parametrize("name", [None, "North Paddock"])
@pytest.mark.parametrize("tool_name", ["confirm_registration", "complete_registration"])
def test_summary_failure_leaves_session_state_untouched(monkeypatch, tool_name, name):
    run_context = _pending_context()
    if tool_name == "complete_registration":
        property_tools.confirm_registration(run_context=run_context)
        name = name or "River Field"
    run_context.session_state["all_properties"] = {"features": []}
    before = copy.deepcopy(run_context.session_state)

    def broken(feature, **kwargs):
        raise RuntimeError("summary-boom")

    monkeypatch.setattr(property_tools, "summarize_feature", broken)
    kwargs = {"name": name} if name else {}
    result = getattr(property_tools, tool_name)(run_context=run_context, **kwargs)

    expected = property_tools.get_tool_result_text("property_tools", tool_name, "error")
    assert result.content == expected
    assert "summary-boom" not in result.content
    assert run_context.session_state == before


def _previous_registration_state():
    previous = [{"feature_id": "old", "coords": [], "metadata": [], "total_area": 1.0, "feature_type": "buffer_area"}]
    return _context(registration_state="final", candidate_properties=previous, all_properties={"features": []})


def _assert_start_failed_atomically(result, run_context, before):
    expected = property_tools.get_tool_result_text(
        "property_tools", "start_buffer_registration_by_coordinate", "error",
    )
    assert result.content == expected
    assert not result.images
    assert run_context.session_state["registration_state"] == before["registration_state"]
    assert run_context.session_state["candidate_properties"] == before["candidate_properties"]
    assert run_context.session_state == before


def test_start_summary_failure_keeps_previous_state(monkeypatch):
    def broken(feature, **kwargs):
        raise RuntimeError("summary-boom")

    monkeypatch.setattr(property_tools, "summarize_feature", broken)
    run_context = _previous_registration_state()
    before = copy.deepcopy(run_context.session_state)

    result = _start(run_context)

    _assert_start_failed_atomically(result, run_context, before)


def test_start_confirmation_text_failure_keeps_previous_state(monkeypatch):
    original = property_tools.get_tool_result_text

    def flaky(group, tool_key, result_key, **kwargs):
        if result_key == "confirm_buffer_area":
            raise RuntimeError("template-boom")
        return original(group, tool_key, result_key, **kwargs)

    monkeypatch.setattr(property_tools, "get_tool_result_text", flaky)
    run_context = _previous_registration_state()
    before = copy.deepcopy(run_context.session_state)

    result = _start(run_context)

    _assert_start_failed_atomically(result, run_context, before)


def test_summarize_feature_without_total_area_uses_safe_summary():
    from domain.utils import feature_utils

    run_context = _pending_context()
    feature = Feature.model_validate(run_context.session_state["candidate_properties"][0])
    feature = feature.model_copy(update={"total_area": None})

    summary = feature_utils.summarize_feature(feature)

    assert "None" not in summary
    assert summary == "approximate circular area (not a real property boundary)"


def test_summarize_feature_with_unknown_placeholder_uses_safe_summary(monkeypatch):
    from domain.utils import feature_utils

    run_context = _pending_context()
    feature = Feature.model_validate(run_context.session_state["candidate_properties"][0])
    config = dict(feature_utils.get_agent_config("single_agent"))
    config["candidate_summary"] = "Location: {latitude}, {longitude} · {foo}"
    monkeypatch.setattr(feature_utils, "get_agent_config", lambda name: config)

    summary = feature_utils.summarize_feature(feature)

    assert summary == feature_utils._safe_summary(feature, config)
    assert feature.id not in summary
    assert "buffer_area" not in summary


@pytest.mark.parametrize("state", ["pending", "final"])
def test_starting_a_buffer_replaces_a_pending_or_final_registration_silently(state):
    run_context = _pending_context()
    run_context.session_state["registration_state"] = state
    first_id = run_context.session_state["candidate_properties"][0]["feature_id"]

    result = _start(run_context, latitude=-33.0, longitude=-56.0, radius=1000)

    assert run_context.session_state["registration_state"] == "pending"
    candidates = run_context.session_state["candidate_properties"]
    assert len(candidates) == 1 and candidates[0]["feature_id"] != first_id
    assert "-33.0, -56.0" in result.content


def test_cancel_registration_from_the_final_state_clears_the_candidate():
    run_context = _pending_context()
    property_tools.confirm_registration(run_context=run_context)
    assert run_context.session_state["registration_state"] == "final"

    property_tools.cancel_registration(run_context=run_context)

    assert run_context.session_state["registration_state"] is None
    assert run_context.session_state["candidate_properties"] == []


def test_cancelled_text_points_to_the_buffer_tool_and_never_to_a_search():
    content = property_tools.cancel_registration(run_context=_pending_context()).content

    assert "start_buffer_registration_by_coordinate" in content
    assert "search" not in content.lower()


SQUARE_GEOJSON = {
    "type": "Polygon",
    "coordinates": [[
        [-47.51, -15.51], [-47.49, -15.51], [-47.49, -15.49], [-47.51, -15.49], [-47.51, -15.51],
    ]],
}


def test_register_polygon_pasted_geojson_creates_a_pending_rural_property():
    import json

    run_context = _context()

    result = property_tools.register_polygon(run_context=run_context, geojson=json.dumps(SQUARE_GEOJSON))

    assert result.images and "rural property boundary" in result.content
    assert "476.59 ha" in result.content
    assert "Feature ID" not in result.content and "rural_property" not in result.content
    candidate = run_context.session_state["candidate_properties"][0]
    assert candidate["feature_type"] == "rural_property"
    assert _metadata(candidate)["center"].startswith("-15.5")
    assert run_context.session_state["registration_state"] == "pending"


def test_register_polygon_uses_an_attached_converted_geojson():
    import json
    from types import SimpleNamespace

    run_context = _context()
    attached = SimpleNamespace(name="farm.geojson", format="geojson", content=json.dumps(SQUARE_GEOJSON).encode())

    result = property_tools.register_polygon(run_context=run_context, files=[attached])

    assert result.images
    candidate = run_context.session_state["candidate_properties"][0]
    assert candidate["feature_type"] == "rural_property"
    assert _metadata(candidate)["source_file"] == "farm.geojson"


def test_register_polygon_reads_the_uploaded_geojson_once():
    import json

    run_context = _context(uploaded_geojson={"name": "property.geojson", "content": json.dumps(SQUARE_GEOJSON)})

    result = property_tools.register_polygon(run_context=run_context)

    assert result.images
    assert "uploaded_geojson" not in run_context.session_state


def test_register_polygon_without_a_boundary_asks_for_one():
    run_context = _context()

    result = property_tools.register_polygon(run_context=run_context)

    assert not result.images and "no boundary" in result.content.lower()
    assert "registration_state" not in run_context.session_state


def test_register_polygon_rejects_invalid_geojson():
    run_context = _context()

    result = property_tools.register_polygon(run_context=run_context, geojson="not json")

    assert not result.images and "could not be read" in result.content
    assert "registration_state" not in run_context.session_state


def test_register_polygon_with_two_pasted_polygons_registers_their_union():
    import json

    second = {"type": "Polygon", "coordinates": [[[-47.31, -15.51], [-47.29, -15.51], [-47.29, -15.49], [-47.31, -15.49], [-47.31, -15.51]]]}
    content = json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": geometry} for geometry in (SQUARE_GEOJSON, second)
    ]})
    run_context = _context()

    result = property_tools.register_polygon(run_context=run_context, geojson=content)

    assert result.images
    candidate = run_context.session_state["candidate_properties"][0]
    assert candidate["total_area"] == pytest.approx(2 * 476.59, rel=0.01)
    assert len(candidate["coords"]) == 2


@pytest.mark.parametrize("tool", ["confirm_registration", "complete_registration"])
@pytest.mark.parametrize("name", ["x" * 500, "North\nPaddock"])
def test_invalid_name_is_refused_without_writing(tool, name):
    run_context = _pending_context()
    before = copy.deepcopy(run_context.session_state)

    result = getattr(property_tools, tool)(run_context=run_context, name=name)

    expected = property_tools.get_tool_result_text("property_tools", tool, "invalid_name", max_length=60)
    assert result.content == expected
    assert run_context.session_state == before
    assert run_context.session_state["registration_state"] == "pending"


def test_name_is_normalized_before_registering():
    run_context = _pending_context()

    property_tools.confirm_registration(run_context=run_context, name="  North   Paddock \t")

    registered = run_context.session_state["all_properties"]["features"]
    assert _metadata(registered[0])["name"] == "North Paddock"


def test_name_of_sixty_characters_is_accepted():
    run_context = _pending_context()

    property_tools.complete_registration(run_context=run_context, name="x" * 60)

    assert len(run_context.session_state["all_properties"]["features"]) == 1


@pytest.mark.parametrize("tool", ["confirm_registration", "complete_registration"])
def test_duplicate_name_is_refused_case_insensitively_without_writing(tool):
    run_context = _pending_context()
    property_tools.complete_registration(run_context=run_context, name="North Paddock")
    _start(run_context)
    before = copy.deepcopy(run_context.session_state)

    result = getattr(property_tools, tool)(run_context=run_context, name="  north paddock ")

    expected = property_tools.get_tool_result_text("property_tools", tool, "duplicate_name", name="north paddock")
    assert result.content == expected
    assert run_context.session_state == before
    assert len(run_context.session_state["all_properties"]["features"]) == 1


def test_a_different_name_registers_normally_after_a_duplicate():
    run_context = _pending_context()
    property_tools.complete_registration(run_context=run_context, name="North Paddock")
    _start(run_context)

    property_tools.complete_registration(run_context=run_context, name="South Paddock")

    names = [_metadata(feature)["name"] for feature in run_context.session_state["all_properties"]["features"]]
    assert names == ["North Paddock", "South Paddock"]


@pytest.mark.parametrize("name", ["", "   ", "\n"])
def test_confirm_with_a_blank_name_only_moves_to_the_naming_step(name):
    run_context = _pending_context()

    property_tools.confirm_registration(run_context=run_context, name=name)

    assert run_context.session_state["registration_state"] == "final"
    assert run_context.session_state.get("all_properties") is None


@pytest.mark.parametrize("name", ["", "   ", "\n"])
def test_complete_with_a_blank_name_is_invalid(name):
    run_context = _pending_context()
    before = copy.deepcopy(run_context.session_state)

    result = property_tools.complete_registration(run_context=run_context, name=name)

    assert result.content == property_tools.get_tool_result_text("property_tools", "complete_registration", "invalid_name", max_length=60)
    assert run_context.session_state == before


def test_boolean_coordinates_are_invalid_not_an_unexpected_error():
    run_context = _context()

    result = _start(run_context, latitude=True, longitude=-47.5)

    assert "unexpected error" not in result.content.lower()
    assert not result.images and run_context.session_state == {}

"""Tests of the registration state machine (domain/agent.py): tools and
instructions per ``registration_state`` (default / pending / final)."""

import pytest
from semente import Calculator
from semente.backends.toolkit import StateContext
from semente.configs.prompts import get_agent_config

from domain import domain_spec
from domain.agent import get_instructions, get_tools
from domain.services.geospatial.geometry import build_buffered_area
from domain.utils.feature_utils import set_registered_features, summarize_feature
from domain.schemas.feature import FeatureMetadata, RegisteredFeatures

STARTERS = {
    "start_buffer_registration_by_coordinate",
    "start_buffer_registration_by_url",
    "register_polygon",
    "start_transect_registration_by_coordinates",
}
WEATHER_TOOLS = {
    "get_monthly_precipitation_forecast", "get_daily_precipitation_forecast", "get_rain_season_onset_forecast",
    "get_dry_season_onset_forecast", "get_temperature_forecast",
}
CALCULATOR_TOOLS = {"add", "subtract", "multiply", "divide", "exponentiate", "square_root"}

_agent_config = get_agent_config("single_agent")
OUTPUT_CONTRACT = _agent_config["output_contract"].strip()


def _context(**session_state) -> StateContext:
    return StateContext(session_state=session_state)


def _tool_names(run_context) -> set[str]:
    names = set()
    for tool in get_tools(run_context):
        names.update(tool.functions if isinstance(tool, Calculator) else [tool.name])
    return names


def _candidate():
    return build_buffered_area(-15.5, -47.5, 300)


def test_domain_spec_wires_dynamic_callables():
    assert domain_spec.name == "Pasto10"
    assert domain_spec.tools is get_tools
    assert domain_spec.instructions is get_instructions


@pytest.mark.parametrize(
    "registration_state, expected",
    [
        (None, {
            *STARTERS, "generate_pasture_map", "get_pasture_area",
            "generate_biomass_map", "get_biomass_total", "generate_biomass_video", *WEATHER_TOOLS, "generate_area_bulletin", *CALCULATOR_TOOLS,
        }),
        ("pending", {"confirm_registration", "cancel_registration", *STARTERS}),
        ("final", {"complete_registration", "cancel_registration", *STARTERS}),
    ],
)
def test_tools_per_state(registration_state, expected):
    run_context = _context(registration_state=registration_state)

    assert _tool_names(run_context) == expected


@pytest.mark.parametrize("registration_state", ["pending", "final"])
def test_pending_and_final_instructions_describe_candidate(registration_state):
    candidate = _candidate()
    run_context = _context(
        registration_state=registration_state,
        candidate_properties=[candidate.model_dump()],
    )

    instructions = get_instructions(run_context)

    assert "Location: -15.5, -47.5 · Radius: 300 m · Area: 28.27 ha" in instructions
    assert "circular area" in instructions
    assert "buffer area" not in instructions
    for internal in (candidate.feature_id, "buffer_area", "Feature ID"):
        assert internal not in instructions
    assert instructions.endswith(OUTPUT_CONTRACT)


def test_feature_type_display_names_say_what_the_geometry_is():
    names = _agent_config["feature_type_names"]

    assert names["buffer_area"] == "approximate circular area (not a real property boundary)"
    assert names["rural_property"] == "rural property boundary (provided by the user)"
    assert names["transect"] == "transect line (a sampling line, not a property boundary)"
    assert set(names) == {"buffer_area", "rural_property", "transect"}


def test_pending_instructions_switch_flows_in_the_same_reply_without_narrating_cancellations():
    pending = _agent_config["instructions_pending_single"]

    assert "different radius" in pending and "location" in pending
    assert "call `start_buffer_registration_by_coordinate` (or `start_buffer_registration_by_url`" in pending
    assert "with the new values right away" in pending
    assert "IN THE SAME REPLY" in pending and 'Never write "one moment"' in pending
    assert "do not narrate a cancellation" in pending and "CURRENT message" in pending


@pytest.mark.parametrize("key", ["instructions_pending_single", "instructions_final"])
def test_every_registration_state_lets_the_user_switch_to_another_area(key):
    text = _agent_config[key]

    assert "start_buffer_registration_by_coordinate" in text
    assert "IN THE SAME REPLY" in text


def test_default_instructions_call_tool_directly_and_convert_dms():
    default = _agent_config["instructions_default"]

    assert "call `start_buffer_registration_by_coordinate` right away" in default
    assert "call `register_polygon`" in default
    assert "call `start_transect_registration_by_coordinates`" in default
    assert "|D| + M/60 + S/3600" in default
    assert "negative for S/W (or when D is already negative)" in default
    assert "Minutes may also come as decimals (e.g. 15°30.5'S)." in default
    assert "Examples: 15°30'0\"S 47°30'0\"W -> -15.5, -47.5; -15°30'0\" -> -15.5." in default


def test_start_tool_description_converts_dms_with_absolute_degrees():
    from semente.configs.prompts import get_tool_description

    description = get_tool_description("property_tools", "start_buffer_registration_by_coordinate")

    assert "|D|" in description and "negative for S/W (or when D is already negative)" in description
    assert "Examples: 15°30'0\"S 47°30'0\"W -> -15.5, -47.5;" in description
    assert "-15°30'0\" -> -15.5." in description


def test_default_instructions_hide_feature_ids_and_type_keys():
    default = _agent_config["instructions_default"]

    assert "Never show feature IDs" in default
    assert "buffer_area" in default
    assert "refer to areas by name, location, label and size (ha)" in default


def test_final_instructions_without_candidate_use_fallback():
    run_context = _context(registration_state="final", candidate_properties=None)

    instructions = get_instructions(run_context)

    assert _agent_config["final_candidate_fallback"].strip() in instructions
    assert instructions.endswith(OUTPUT_CONTRACT)


def test_default_instructions_without_registrations():
    instructions = get_instructions(_context())

    assert _agent_config["registrations_empty"].strip() in instructions
    assert _agent_config["instructions_default"].strip() in instructions
    assert instructions.endswith(OUTPUT_CONTRACT)


def test_default_instructions_list_registered_areas():
    feature = _candidate()
    feature.metadata.append(FeatureMetadata(key="name", value="North Paddock"))
    session_state = {}
    set_registered_features(session_state, RegisteredFeatures(features=[feature]))

    instructions = get_instructions(_context(**session_state))

    assert "<registrations>" in instructions
    assert "- North Paddock: " in instructions
    assert summarize_feature(feature) in instructions
    assert _agent_config["registrations_empty"].strip() not in instructions
    assert instructions.endswith(OUTPUT_CONTRACT)


def _registrations_block(instructions: str) -> str:
    return instructions.split("<registrations>\n", 1)[1].split("\n</registrations>", 1)[0]


def test_default_instructions_registrations_hide_ids_and_type_keys():
    feature = _candidate()
    feature.metadata.append(FeatureMetadata(key="name", value="Pasto Norte"))
    session_state = {}
    set_registered_features(session_state, RegisteredFeatures(features=[feature]))

    instructions = get_instructions(_context(**session_state))
    block = _registrations_block(instructions)

    assert block == f"- Pasto Norte: {summarize_feature(feature)}"
    assert "Pasto Norte" in instructions
    assert "Radius: 300 m" in instructions
    assert feature.id not in instructions
    assert "Feature ID" not in instructions
    assert "<buffer_area>" not in instructions
    # instructions_default mentions "buffer_area" in its "never show" rule, so check the block itself.
    assert "buffer_area" not in block


def test_default_instructions_unnamed_registration_uses_type_fallback():
    feature = _candidate()
    session_state = {}
    set_registered_features(session_state, RegisteredFeatures(features=[feature]))

    block = _registrations_block(get_instructions(_context(**session_state)))

    assert block == f"- {_agent_config['feature_type_fallback'].strip()}: {summarize_feature(feature)}"


def test_default_instructions_describe_pasture_tools_and_guard_against_invented_figures():
    default = _agent_config["instructions_default"]

    assert "generate_pasture_map" in default and "get_pasture_area" in default
    assert "If no tool has returned data, do not present map-based figures or results." in default
    for brazil_term in ("MapBiomas", "SICAR", "CAR "):
        assert brazil_term not in default


def test_default_instructions_describe_biomass_tools_and_semantics():
    default = _agent_config["instructions_default"]

    assert "generate_biomass_map" in default and "get_biomass_total" in default
    assert "NOT standing biomass and NOT available forage" in default
    assert "Never compare annual figures with monthly ones" in default
    assert "do not present biomass figures or maps" in default
    for brazil_term in ("MapBiomas", "SICAR", "Embrapa"):
        assert brazil_term not in default


def test_biomass_rule_allows_stocking_capacity_only_through_the_skill():
    default = _agent_config["instructions_default"]

    assert "EXCEPT by following the `ua-calculator` skill" in default
    assert "never by multiplying a month by 12" in default


@pytest.mark.parametrize("key", ["instructions_default", "instructions_pending_single", "instructions_final"])
def test_every_state_routes_google_maps_links_to_the_url_tool(key):
    text = _agent_config[key]

    assert "start_buffer_registration_by_url" in text
    assert "Google Maps" in text
    assert "a map link" not in text and "from a name, an address or a link" not in text
    assert "a link that is not from Google Maps" in text or key == "instructions_default"


def test_default_instructions_call_the_url_tool_in_the_same_reply_without_permission():
    default = _agent_config["instructions_default"]

    assert "call `start_buffer_registration_by_url` with the link exactly as sent, in the SAME reply" in default
    assert "without asking for permission" in default
    assert "GeoJSON" in default and "place name or address" in default
    assert "a link that is not from Google Maps" in default


def test_url_tool_texts_cover_every_failure():
    from semente.configs.prompts import get_tool_description, get_tool_result_text

    description = get_tool_description("property_tools", "start_buffer_registration_by_url")
    assert "Google Maps" in description and "url (str)" in description
    for key in ("no_coordinates", "unsupported_link", "link_unreachable", "invalid_radius", "invalid_coordinates", "error"):
        text = get_tool_result_text(
            "property_tools", "start_buffer_registration_by_url", key,
            radius=5, min_radius=50, max_radius=1000, latitude=1, longitude=2, max_latitude=85,
        )
        assert text.strip() and "{" not in text


@pytest.mark.parametrize("state", ["pending", "final"])
def test_analysis_requests_while_an_area_is_pending_are_deferred_not_refused(state):
    instructions = get_instructions(_context(registration_state=state, candidate_properties=[_candidate()]))

    assert "ANALYSIS REQUESTS" in instructions and "do not say the feature is unavailable" in instructions


@pytest.mark.parametrize("registration_state", [None, "pending", "final"])
def test_every_state_turns_a_shared_coordinate_or_pin_into_a_circle_in_the_same_reply(registration_state):
    instructions = get_instructions(_context(registration_state=registration_state))

    assert "EXACTLY ONE latitude/longitude pair" in instructions
    assert "location pin" in instructions and "Lat: -33.0 Long: -56.0" in instructions
    assert "IN THE SAME REPLY" in instructions and "default radius" in instructions
    assert "never call the circular area \"your property\" or \"your farm\"" in instructions
    assert instructions.rstrip().endswith(_agent_config["output_contract"].strip())


def test_the_coordinate_rule_is_defined_once_and_reused_by_every_state():
    rule = _agent_config["coordinate_share_rule"].strip()
    for state in (None, "pending", "final"):
        context = _context(registration_state=state, candidate_properties=[_candidate().model_dump()])
        assert get_instructions(context).count(rule) == 1


def test_output_contract_forbids_tables_short_lists_and_above_below_image_references():
    contract = _agent_config["output_contract"]

    assert "never use markdown tables, headings or `---`" in contract
    assert '"above" or "below"' in contract


def test_register_polygon_rules_do_not_depend_on_the_attachment_note():
    for key in ("instructions_default", "instructions_pending_single", "instructions_final", "instructions_final_transect"):
        assert 'with or without the note "[Geospatial file attached' in _agent_config[key]


def test_tool_yaml_texts_contain_no_markdown_tables():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "domain" / "prompts" / "tools.yml").read_text(encoding="utf-8")

    assert "|---" not in text and "| ---" not in text


@pytest.mark.parametrize("registration_state", [None, "pending", "final"])
def test_coordinate_rule_leaves_transects_polygons_and_links_to_their_tools(registration_state):
    instructions = get_instructions(_context(registration_state=registration_state))

    assert "does NOT cover" in instructions
    assert "start_transect_registration_by_coordinates" in instructions and "never extract a coordinate from the link" in instructions


def test_prompts_never_claim_a_save_without_a_tool_confirmation():
    assert "NEVER say that something was saved, registered, updated or noted unless a tool result in THIS turn confirmed it" in _agent_config["output_contract"]
    for key in ("instructions_final", "instructions_final_transect"):
        assert "ONLY if its result says so" in _agent_config[key]
        assert "already used" in _agent_config[key]

"""Consistency between the prompt YAMLs and the tools the agent really has.

Every back-quoted tool name in ``agents.yml`` and ``tools.yml`` must exist among the tools of ``get_tools`` (or be a
Semente framework tool listed explicitly below); the instructions of a state may only name tools available in that
state; and the tools available per state must match the ``get_tools`` docstring.
"""

import re
from pathlib import Path

import pytest
import yaml
from semente import Calculator
from semente.backends.toolkit import StateContext

from domain.agent import get_tools

PROMPTS = Path(__file__).resolve().parents[1] / "domain" / "prompts"
SEMENTE_TOOLS = {"update_persona_name", "update_persona_role", "get_skill_instructions", "accept_terms_and_conditions"}
TOOL_NAME = re.compile(r"`((?:start|generate|get|register|confirm|complete|cancel|update|accept|consult|record|create|remove)_[a-z_]+)`")
STATE_KEYS = {
    None: ("instructions_default",),
    "pending": ("instructions_pending_single", "instructions_pending_transect"),
    "final": ("instructions_final", "instructions_final_transect"),
}


def _tools_of(state) -> set[str]:
    names = set()
    for tool in get_tools(StateContext(session_state={"registration_state": state})):
        names.update(tool.functions if isinstance(tool, Calculator) else [tool.name])
    return names


def _names_in(text: str) -> set[str]:
    return set(TOOL_NAME.findall(text))


def _agent_texts() -> dict:
    return yaml.safe_load((PROMPTS / "agents.yml").read_text(encoding="utf-8"))["single_agent"]


def test_every_tool_name_in_the_prompts_exists():
    available = set().union(*(_tools_of(state) for state in STATE_KEYS)) | SEMENTE_TOOLS
    for filename in ("agents.yml", "tools.yml"):
        unknown = _names_in((PROMPTS / filename).read_text(encoding="utf-8")) - available
        assert not unknown, f"{filename} names tools that do not exist: {sorted(unknown)}"


@pytest.mark.parametrize("state", list(STATE_KEYS), ids=str)
def test_state_instructions_name_only_tools_available_in_that_state(state):
    texts = _agent_texts()
    allowed = _tools_of(state) | SEMENTE_TOOLS
    for key in STATE_KEYS[state] + ("coordinate_share_rule",):
        unknown = _names_in(texts[key]) - allowed
        assert not unknown, f"{key} names tools unavailable in state {state}: {sorted(unknown)}"


def test_tools_yml_describes_every_registered_tool():
    described = {name for group in yaml.safe_load((PROMPTS / "tools.yml").read_text(encoding="utf-8")).values() if isinstance(group, dict) for name in group}
    registered = set().union(*(_tools_of(state) for state in STATE_KEYS)) - {"add", "subtract", "multiply", "divide", "exponentiate", "square_root"}
    assert registered <= described


def test_get_tools_docstring_matches_the_tools_of_each_state():
    doc = get_tools.__doc__
    segments = {
        "pending": doc[doc.index('``"pending"``'):doc.index('``"final"``')],
        "final": doc[doc.index('``"final"``'):doc.index("otherwise (default)")],
        None: doc[doc.index("otherwise (default)"):doc.index("Args:")],
    }
    starters = _tools_of("pending") & _tools_of("final") - {"cancel_registration"}
    for state, segment in segments.items():
        available = _tools_of(state)
        documented = _names_in(segment.replace("``", "`"))
        assert documented <= available, f"docstring of {state}: {sorted(documented - available)}"
        state_specific = {name for name in available if name.startswith(("confirm_", "complete_", "cancel_", "generate_", "get_pasture", "get_biomass"))}
        assert documented >= state_specific, f"docstring of {state} omits {sorted(state_specific - documented)}"
    assert starters <= _names_in(segments["final"].replace("``", "`"))
    assert _tools_of("pending") != _tools_of("final") != _tools_of(None)

"""Default desktop tool registry builder."""

from __future__ import annotations

from omadive.tools.hyprland import register_hyprland_tools
from omadive.tools.input import register_input_tools
from omadive.tools.omarchy import register_omarchy_tools
from omadive.tools.registry import ToolRegistry, ToolResult, ToolRisk, ToolSpec
from omadive.tools.system import register_system_tools


def create_default_registry() -> ToolRegistry:
    """Create a ToolRegistry populated with all Hyprland, Wayland, system, and Omarchy desktop tools."""
    registry = ToolRegistry()
    register_hyprland_tools(registry)
    register_input_tools(registry)
    register_system_tools(registry)
    register_omarchy_tools(registry)
    return registry


__all__ = [
    "ToolRegistry",
    "ToolResult",
    "ToolRisk",
    "ToolSpec",
    "create_default_registry",
]

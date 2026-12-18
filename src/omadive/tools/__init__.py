"""Default desktop tool registry builder."""

from __future__ import annotations

from omadive.tools.coding import register_coding_tools
from omadive.tools.hyprland import register_hyprland_tools
from omadive.tools.input import register_input_tools
from omadive.tools.motor import register_motor_tools
from omadive.tools.omarchy import register_omarchy_tools
from omadive.tools.pointer import register_pointer_tools
from omadive.tools.registry import ToolRegistry, ToolResult, ToolRisk, ToolSpec
from omadive.tools.system import register_system_tools
from omadive.tools.vision import register_vision_tools


def create_default_registry() -> ToolRegistry:
    """Create a ToolRegistry populated with all Hyprland, Wayland, vision, pointer, coding, system, and Omarchy tools."""
    registry = ToolRegistry()
    register_hyprland_tools(registry)
    register_input_tools(registry)
    register_system_tools(registry)
    register_omarchy_tools(registry)
    register_vision_tools(registry)
    register_pointer_tools(registry)
    register_motor_tools(registry)
    register_coding_tools(registry)
    return registry


__all__ = [
    "ToolRegistry",
    "ToolResult",
    "ToolRisk",
    "ToolSpec",
    "create_default_registry",
]

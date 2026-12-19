"""Tool registration for delegating continuous visual-motor GUI tasks to a pluggable worker."""

from __future__ import annotations

import asyncio
from typing import Any

from omadive.config import MotorConfig
from omadive.tools.registry import ToolRegistry, ToolRisk

_default_motor_config: MotorConfig = MotorConfig()


def set_default_motor_config(motor_cfg: MotorConfig) -> None:
    """Configure the active `MotorConfig` from `OmadiveConfig.motor` (prevents untrusted LLM endpoint overrides)."""
    global _default_motor_config
    _default_motor_config = motor_cfg.model_copy(deep=True)


def get_default_motor_config() -> MotorConfig:
    return _default_motor_config


async def run_vision_motor(
    task: str,
    *,
    scope: str = "active_window",
    max_steps: int | None = None,
    target_fps: float | None = None,
    preview_only: bool = False,
) -> dict[str, Any]:
    """Delegate a bounded continuous visual-motor GUI interaction to the configured worker (Dexter-1 / Valen)."""
    clean_task = (task or "").strip()
    if not clean_task:
        raise ValueError("task must be a non-empty description of the visual-motor interaction.")
    norm_scope = (scope or "active_window").strip().lower()
    if norm_scope not in {"active_window", "monitor", "full"}:
        raise ValueError("scope must be one of: active_window, monitor, full")

    # Lazy import avoids circular dependency when importing `omadive.motor` or `omadive.doctor` standalone
    from omadive.motor import VisionMotorRunner, create_vision_motor_client

    cfg = _default_motor_config
    # Offload endpoint creation/auto-discovery (`omarchy models status`) off the asyncio event loop
    client = await asyncio.to_thread(create_vision_motor_client, cfg)
    runner = VisionMotorRunner(client, motor_cfg=cfg)
    result = await runner.run(
        clean_task,
        scope=norm_scope,
        max_steps=max_steps,
        target_fps=target_fps,
        preview_only=preview_only,
    )
    return result.to_dict()


def register_motor_tools(registry: ToolRegistry) -> None:
    """Register the pluggable live vision-motor delegation tool."""
    registry.register(
        name="run_vision_motor",
        description=(
            "Delegate a continuous, high-frequency visual-motor GUI interaction (e.g. dragging sliders, "
            "fine visual positioning, drawing, or multi-step visual manipulation) to the user's configured "
            "vision-motor worker (such as Dexter-1 0.8B or Valen-Decision-1.5 over WebSocket or MCP). "
            "Enforces Omadive's physical mouse takeover guard, held-button release, confidence escalation, "
            "and `omadive abort` kill-switch."
        ),
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Concise visual-motor objective (e.g. 'Drag the volume slider to 50%').",
                },
                "scope": {
                    "type": "string",
                    "enum": ["active_window", "monitor", "full"],
                    "description": "Screen capture scope streamed to the worker (default 'active_window').",
                },
                "max_steps": {
                    "type": "integer",
                    "description": "Optional safety cap on motor control steps (1-200; defaults to config.motor.max_steps).",
                },
                "target_fps": {
                    "type": "number",
                    "description": "Optional frame rate sent to the worker (0.5-30.0 FPS; defaults to config.motor.target_fps).",
                },
                "preview_only": {
                    "type": "boolean",
                    "description": "If true, render planned targets on the click-through overlay without moving/clicking.",
                },
            },
            "required": ["task"],
        },
        handler=run_vision_motor,
        risk=ToolRisk.ACTION,
        category="pointer",
    )

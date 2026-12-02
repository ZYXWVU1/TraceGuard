from traceguard.schemas.benchmark import ChaosConfig, ChaosProfile, ChaosType

# The benchmark uses a short delay so the overlay reliably appears before the next action.
CHAOS_PRESETS = {
    kind: ChaosConfig(chaos_type=kind, render_delay_ms=10 if kind == ChaosType.MODAL_TIMING else 250)
    for kind in ChaosType
}
PERMANENT_DRIFT = ChaosProfile(
    name="permanent_ui_drift",
    configs=(CHAOS_PRESETS[ChaosType.LOCATOR_STRUCTURAL], CHAOS_PRESETS[ChaosType.MODAL_TIMING]),
)

__all__ = ["CHAOS_PRESETS", "PERMANENT_DRIFT", "ChaosConfig", "ChaosProfile", "ChaosType"]

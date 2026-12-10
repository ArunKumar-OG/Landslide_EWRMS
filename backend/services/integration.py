from pathlib import Path

from backend.schemas.status import IntegrationStatus

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_integration_status() -> IntegrationStatus:
    """Check file presence only; never load models or execute hardware code."""
    script = PROJECT_ROOT / "scripts" / "run_v1_decision_demo.py"
    return IntegrationStatus(decision_demo_script_present=script.is_file())

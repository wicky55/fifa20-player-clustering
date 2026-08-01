"""Central configuration. One source of truth for paths, seeds, and column groups."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR    = PROJECT_ROOT / "dataset"
MODELS_DIR  = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
LOGS_DIR    = PROJECT_ROOT / "logs"

for _d in (MODELS_DIR, REPORTS_DIR, FIGURES_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
K_RANGE = range(2, 13)
SILHOUETTE_SAMPLE = 5000      # silhouette_score is O(n^2); never run it on all 18k
AGGLOM_SAMPLE = 6000          # Ward linkage is O(n^2) memory; subsample or die

# The 34 outfield skill attributes named in the project brief. These are the ONLY
# features used for clustering. Overall, Potential, Position, Value and Wage are
# deliberately excluded -- the brief is explicit that clustering must describe
# skillset, not talent tier.
SKILL_ATTRS = [
    "Crossing", "Finishing", "HeadingAccuracy", "ShortPassing", "Volleys",
    "Dribbling", "Curve", "FKAccuracy", "LongPassing", "BallControl",
    "Acceleration", "SprintSpeed", "Agility", "Reactions", "Balance",
    "ShotPower", "Jumping", "Stamina", "Strength", "LongShots",
    "Aggression", "Interceptions", "Positioning", "Vision", "Penalties",
    "Composure", "Marking", "StandingTackle", "SlidingTackle",
]
EXTRA_FEATURES = ["WeakFoot", "PreferredFoot", "AttackWorkRate", "DefenseWorkRate"]

POSITION_SKILLS = ["ST", "RS", "LS", "CF", "RF", "LF", "RW", "LW"]

POSITION_GROUPS = {
    "Striker":    ["ST", "RS", "LS"],
    "Forward":    ["CF", "RF", "LF"],
    "Winger":     ["RW", "LW"],
    "Midfielder": ["CAM", "LAM", "RAM", "CM", "LCM", "RCM", "LM", "RM",
                   "CDM", "LDM", "RDM"],
    "Defender":   ["CB", "LCB", "RCB", "LB", "RB", "LWB", "RWB"],
    "Goalkeeper": ["GK"],
}

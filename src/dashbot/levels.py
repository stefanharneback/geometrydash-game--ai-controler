from dataclasses import dataclass

STEAM_GAME_VERSION = "2.2091"
STEAM_BUILD = "26002420"


@dataclass(frozen=True, slots=True)
class LevelSpec:
    level_id: int
    slug: str
    name: str
    mode: str = "classic"
    game_version: str = STEAM_GAME_VERSION
    steam_build: str = STEAM_BUILD


MAIN_LEVELS: tuple[LevelSpec, ...] = (
    LevelSpec(1, "stereo-madness", "Stereo Madness"),
    LevelSpec(2, "back-on-track", "Back on Track"),
    LevelSpec(3, "polargeist", "Polargeist"),
    LevelSpec(4, "dry-out", "Dry Out"),
    LevelSpec(5, "base-after-base", "Base After Base"),
    LevelSpec(6, "cant-let-go", "Can't Let Go"),
    LevelSpec(7, "jumper", "Jumper"),
    LevelSpec(8, "time-machine", "Time Machine"),
    LevelSpec(9, "cycles", "Cycles"),
    LevelSpec(10, "xstep", "xStep"),
    LevelSpec(11, "clutterfunk", "Clutterfunk"),
    LevelSpec(12, "theory-of-everything", "Theory of Everything"),
    LevelSpec(13, "electroman-adventures", "Electroman Adventures"),
    LevelSpec(14, "clubstep", "Clubstep"),
    LevelSpec(15, "electrodynamix", "Electrodynamix"),
    LevelSpec(16, "hexagon-force", "Hexagon Force"),
    LevelSpec(17, "blast-processing", "Blast Processing"),
    LevelSpec(18, "theory-of-everything-2", "Theory of Everything 2"),
    LevelSpec(19, "geometrical-dominator", "Geometrical Dominator"),
    LevelSpec(20, "deadlocked", "Deadlocked"),
    LevelSpec(21, "fingerdash", "Fingerdash"),
    LevelSpec(22, "dash", "Dash"),
)

STEAM_LEVELS: dict[str, LevelSpec] = {level.slug: level for level in MAIN_LEVELS}

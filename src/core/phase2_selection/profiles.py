from __future__ import annotations

SEMANTIC_PROFILE = "semantic"
TOPOLOGY_ONLY_PROFILE = "topology_only"
STRUCTURAL_ONLY_PROFILE = "structural_only"
RAW_STATIC_PROFILE = "raw_static"
BROAD_TYPED_PROFILE = "broad_typed"
NO_SEMANTIC_RANKING_PROFILE = "no_semantic_ranking"

ALLOWED_SELECTION_PROFILES = {
    SEMANTIC_PROFILE,
    TOPOLOGY_ONLY_PROFILE,
    STRUCTURAL_ONLY_PROFILE,
    RAW_STATIC_PROFILE,
    BROAD_TYPED_PROFILE,
    NO_SEMANTIC_RANKING_PROFILE,
}


def uses_semantic_selection(profile: str) -> bool:
    return profile == SEMANTIC_PROFILE


def suppresses_semantic_selection(profile: str) -> bool:
    return profile in {STRUCTURAL_ONLY_PROFILE, RAW_STATIC_PROFILE}


def is_raw_static(profile: str) -> bool:
    return profile == RAW_STATIC_PROFILE


def is_broad_typed(profile: str) -> bool:
    return profile == BROAD_TYPED_PROFILE


def is_no_semantic_ranking(profile: str) -> bool:
    return profile in {TOPOLOGY_ONLY_PROFILE, NO_SEMANTIC_RANKING_PROFILE}

"""Task families for Round 2 (pre-assigned before Round 2 data were seen; six families per the pre-registration)."""
FAMILY = {
    # knowledge QA
    "gpqa_diamond": "knowledge QA", "mmlu": "knowledge QA", "simpleqa_verified": "knowledge QA", "hle": "knowledge QA",
    "trivia_qa": "knowledge QA", "open_book_qa": "knowledge QA", "arc_ai2": "knowledge QA", "piqa": "knowledge QA",
    "hella_swag": "knowledge QA", "wino_grande": "knowledge QA", "lambada": "knowledge QA", "adversarial_nli": "knowledge QA",
    "superglue": "knowledge QA", "dtbench": "knowledge QA", "critpt": "knowledge QA",
    # math
    "math_level_5": "math", "otis_mock_aime_2024_2025": "math", "frontiermath": "math", "frontiermath_tier_4": "math",
    "frontiermath_tiers_1_3_v2": "math", "frontiermath_tier_4_v2": "math", "gsm8k": "math", "proofbench": "math",
    # coding
    "swe_bench_verified": "coding", "aider_polyglot": "coding", "terminalbench": "coding", "frontiercode": "coding",
    "frontierswe": "coding", "scicode": "coding", "live_bench": "coding", "weirdml": "coding", "weirdml_v3": "coding",
    "cybench": "coding", "gso": "coding", "cad_eval": "coding", "posttrainbench": "coding", "mirrorcode": "coding", "lmca": "coding",
    "exploitbench": "coding",
    # agentic / long-horizon
    "os_world": "agentic / long-horizon", "osworld_2": "agentic / long-horizon", "the_agent_company": "agentic / long-horizon",
    "apex_agents": "agentic / long-horizon", "vending_bench_2": "agentic / long-horizon", "rli": "agentic / long-horizon",
    "balrog": "agentic / long-horizon", "gdpval": "agentic / long-horizon", "metr_time_horizons": "agentic / long-horizon",
    "deepresearchbench": "agentic / long-horizon", "furniture_assembly": "agentic / long-horizon", "spireclimb": "agentic / long-horizon",
    # reasoning
    "simplebench": "reasoning", "arc_agi": "reasoning", "arc_agi_2": "reasoning", "bbh": "reasoning", "chess_puzzles": "reasoning",
    "mystery_game_puzzles": "reasoning", "geobench": "reasoning", "vpct": "reasoning", "ebr_bench": "reasoning",
    "surface_evolver_bench": "reasoning", "cl_bench": "reasoning", "cl_bench_life": "reasoning",
    # writing / long-context
    "fictionlivebench": "writing / long-context", "lech_mazur_writing": "writing / long-context",
}

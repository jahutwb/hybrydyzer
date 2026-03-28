"""Run source-axis hybridization from a full alignment artifact and YAML config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrydyzer.config.loader import load_hybridization_config
from hybrydyzer.hybridization.runner import build_hybridization_plan
from hybrydyzer.models.alignment import AlignmentRunArtifact
from hybrydyzer.paths import CONFIG_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment-json", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument(
        "--config",
        default=str(CONFIG_DIR / "hybridization_config.yaml"),
        help="Path to hybridization YAML config",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    output_path = Path(args.output_json)
    alignment_path = Path(args.alignment_json)

    config = load_hybridization_config(config_path)
    alignment_payload = json.loads(alignment_path.read_text(encoding="utf-8"))
    alignment_artifact = AlignmentRunArtifact.model_validate(alignment_payload)

    plan = build_hybridization_plan(alignment_artifact, config=config.to_runner_config())
    plan.metadata.update(
        {
            "config_path": str(config_path),
            "reader_model_id": config.reader_model_id,
            "curve_spec": config.target_curve.model_dump(mode="json"),
            "budget_ranking": config.selection_policy.budget.ranking.model_dump(mode="json"),
            "free_selection": config.selection_policy.free.model_dump(mode="json"),
            "diagnostics": {
                "unit_count": len(plan.unit_decisions),
                "selected_candidate_count": len(plan.selected_candidates),
                "free_candidate_count": sum(
                    1 for candidate in plan.selected_candidates if candidate.selection_mode == "free"
                ),
                "budget_candidate_count": sum(
                    1 for candidate in plan.selected_candidates if candidate.selection_mode == "budget"
                ),
            },
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(plan.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "output_json": str(output_path),
                "reader_model_id": config.reader_model_id,
                "unit_count": len(plan.unit_decisions),
                "selected_candidate_count": len(plan.selected_candidates),
                "free_candidate_count": sum(
                    1 for candidate in plan.selected_candidates if candidate.selection_mode == "free"
                ),
                "budget_candidate_count": sum(
                    1 for candidate in plan.selected_candidates if candidate.selection_mode == "budget"
                ),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

from pathlib import Path

from hybrydyzer.config.loader import load_yaml


def test_load_yaml_reads_mapping(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("version: 1\nname: test\n", encoding="utf-8")

    result = load_yaml(config_path)

    assert result == {"version": 1, "name": "test"}


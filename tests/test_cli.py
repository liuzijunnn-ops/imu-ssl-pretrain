from __future__ import annotations

from pathlib import Path

from imu_ssl_pretrain.cli import main


def test_cli_version(capsys) -> None:
    try:
        main(["--version"])
    except SystemExit as exc:
        assert exc.code == 0
    out = capsys.readouterr().out
    assert "0.1.0" in out


def test_cli_generate_and_tiny_demo(tmp_path: Path, capsys) -> None:
    out = tmp_path / "demo.npz"
    assert main(["generate-demo-data", "--out", str(out), "--seed", "3"]) == 0
    assert out.exists()

    # Tiny demo for CLI smoke (keep epochs low).
    rc = main(
        [
            "demo",
            "--output-dir",
            str(tmp_path / "results"),
            "--figure-dir",
            str(tmp_path / "figures"),
            "--epochs",
            "2",
            "--down-epochs",
            "5",
            "--shots",
            "1,5",
            "--seeds",
            "1",
            "--seed",
            "3",
        ]
    )
    assert rc == 0
    assert (tmp_path / "results" / "fewshot_summary.csv").exists()
    assert (tmp_path / "figures" / "fewshot_curves.png").exists()
    captured = capsys.readouterr().out
    assert "synthetic-demo" in captured.lower() or "Demo complete" in captured

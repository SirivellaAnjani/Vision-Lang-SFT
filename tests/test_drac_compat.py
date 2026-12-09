"""Unit tests for DRAC / Fir compatibility adaptations in code-drac."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import REPO
from vlsft import frozen, main_gen, main_queue, p2, paths
from vlsft.config import load_config


def _cfg() -> object:
    return load_config(
        REPO / "configs" / "base.yaml",
        REPO / "configs" / "arms" / "A1.yaml",
        stage="main",
        pilot=False,
    )


def test_resolve_server_root_priority_and_tilde_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _cfg()
    monkeypatch.delenv(paths.SERVER_ROOT_ENV, raising=False)
    assert paths.resolve_server_root(cfg, None) == Path("/data/DLproject")

    monkeypatch.setenv(paths.SERVER_ROOT_ENV, "/scratch/anjani/dlproject")
    assert paths.resolve_server_root(cfg, None) == Path("/scratch/anjani/dlproject")
    assert paths.resolve_server_root(cfg, Path("/tmp/override")) == Path("/tmp/override")

    monkeypatch.setenv(paths.SERVER_ROOT_ENV, "~/dlproject")
    with pytest.raises(ValueError, match="~"):
        paths.resolve_server_root(cfg, None)
    with pytest.raises(ValueError, match="~"):
        paths.resolve_server_root(cfg, Path("~/bad"))


def test_resolve_local_root_slurm_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(paths.LOCAL_ROOT_ENV, raising=False)
    monkeypatch.delenv("SLURM_TMPDIR", raising=False)
    assert paths.resolve_local_root() == Path(paths.LOCAL_ROOT)

    monkeypatch.setenv("SLURM_TMPDIR", "/localscratch/anjani.12345.0")
    assert paths.resolve_local_root() == Path("/localscratch/anjani.12345.0/dlproject")

    monkeypatch.setenv(paths.LOCAL_ROOT_ENV, "/localscratch/custom")
    assert paths.resolve_local_root() == Path("/localscratch/custom")


def test_local_models_root_defaults_to_slurm_tmpdir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(frozen.LOCAL_MODELS_ENV, raising=False)
    monkeypatch.delenv("SLURM_TMPDIR", raising=False)
    assert frozen.local_models_root() == Path(frozen.LOCAL_MODELS_DEFAULT)

    monkeypatch.setenv("SLURM_TMPDIR", "/localscratch/job42")
    assert frozen.local_models_root() == Path("/localscratch/job42/models")

    monkeypatch.setenv(frozen.LOCAL_MODELS_ENV, "off")
    assert frozen.local_models_root() is None

    monkeypatch.setenv(frozen.LOCAL_MODELS_ENV, "/custom/models")
    assert frozen.local_models_root() == Path("/custom/models")


def test_score_python_prefix_and_score_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(p2.SCORE_PYTHON_ENV, raising=False)
    monkeypatch.delenv(p2.SCORE_ENV_VAR, raising=False)
    monkeypatch.delenv(p2.STANZA_DIR_ENV, raising=False)
    assert p2.score_python_prefix() == [*p2.UV_SCORE, "python"]

    monkeypatch.setenv(p2.SCORE_PYTHON_ENV, "/localscratch/envs/score/bin/python")
    monkeypatch.setenv(p2.SCORE_ENV_VAR, "/localscratch/envs/score")
    monkeypatch.setenv(p2.STANZA_DIR_ENV, "/localscratch/cache/stanza")

    assert p2.score_python_prefix() == ["/localscratch/envs/score/bin/python"]
    cmd = main_gen.score_cmd("main-gen-x", ["s1"], Path("out.txt"), "0")
    assert cmd[0] == "/localscratch/envs/score/bin/python"
    assert cmd[1].endswith("score.py")

    env = p2.score_env(Path("/scratch/dlproject"), "0", Path("/localscratch/models/scorers-v1"))
    assert env["UV_PROJECT_ENVIRONMENT"] == "/localscratch/envs/score"
    assert env["STANZA_RESOURCES_DIR"] == "/localscratch/cache/stanza"
    assert env["VLSFT_SERVER_ROOT"] == str(Path("/scratch/dlproject"))


def test_main_queue_forwards_server_root() -> None:
    item = main_queue.parse_item("A1:1000:merger=1e-4")
    cmd = main_queue.train_cmd(item, "main", False, server_root=Path("/scratch/dlproject"))
    assert "--server-root" in cmd
    assert cmd[cmd.index("--server-root") + 1] == str(Path("/scratch/dlproject"))


def test_warmup_allow_non_opt_flag(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("vlsft_warmup_mod", REPO / "score" / "warmup.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    staging = tmp_path / "scorers-v1"
    env = {
        "HF_HUB_CACHE": str(staging / "hf"),
        "NLTK_DATA": str(staging / "nltk"),
        "STANZA_RESOURCES_DIR": str(tmp_path / "stanza"),
    }
    # Default university-server behavior still rejects non-/opt paths
    assert any("/opt" in p for p in mod.check_setup(staging, env))
    # DRAC flag allows $SCRATCH / $SLURM_TMPDIR staging while keeping all other guards
    assert mod.check_setup(staging, env, allow_non_opt=True) == []
    assert any(
        "offline" in p
        for p in mod.check_setup(staging, {**env, "HF_HUB_OFFLINE": "1"}, allow_non_opt=True)
    )


def test_bootstrap_freeze_with_canonical_source_verifies_and_fails_closed(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "drac_bootstrap_frozen", REPO / "scripts" / "drac_bootstrap_frozen.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["drac_bootstrap_frozen"] = mod
    spec.loader.exec_module(mod)

    run_folder = tmp_path / "runs" / "pilot-p0b-all-s42-split-20261209-000000-abcdef"
    run_folder.mkdir(parents=True)
    (run_folder / "monitor_ids.csv").write_text("uid\n1\n2\n", encoding="utf-8")

    # Compute what SHA256SUMS should be under canonical SOURCE
    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "monitor_ids.csv").write_text("uid\n1\n2\n", encoding="utf-8")
    (ref / frozen.SOURCE_FILE).write_text(
        mod.CANONICAL_SOURCES["monitor_ids"] + "\n", encoding="utf-8"
    )
    (ref / frozen.SUMS_FILE).write_text(frozen.sums_text(ref), encoding="utf-8")
    expected_sha = frozen.sha256_file(ref / frozen.SUMS_FILE)

    processed = tmp_path / "processed"
    processed.mkdir()
    folder, sha = mod.freeze_with_canonical_source(
        run_folder=run_folder,
        preset="monitor_ids",
        processed_root=processed,
        version=1,
        expected_sha256=expected_sha,
    )
    assert sha == expected_sha
    assert (folder / frozen.SOURCE_FILE).read_text(
        encoding="utf-8"
    ).strip() == mod.CANONICAL_SOURCES["monitor_ids"]

    # Fail closed on a mismatch and remove the bad directory
    processed_bad = tmp_path / "processed_bad"
    processed_bad.mkdir()
    with pytest.raises(frozen.HashMismatchError):
        mod.freeze_with_canonical_source(
            run_folder=run_folder,
            preset="monitor_ids",
            processed_root=processed_bad,
            version=1,
            expected_sha256="0" * 64,
        )
    assert not (processed_bad / "monitor_ids-v1").exists()


def test_slurm_inline_python_parses_cleanly_in_py311() -> None:
    """DRAC-BUGS-AND-GOTCHAS.md #17: every inline Python heredoc in slurm/ parses cleanly."""
    slurm_dir = REPO / "slurm"
    checked = 0
    for path in sorted(slurm_dir.glob("*.sbatch")):
        text = path.read_text(encoding="utf-8")
        assert "\r\n" not in text, f"CRLF found in {path.name}"
        lines = text.splitlines()
        i = 0
        while i < len(lines):
            if "<<'PYEOF'" in lines[i]:
                block = []
                i += 1
                while i < len(lines) and lines[i].strip() != "PYEOF":
                    block.append(lines[i])
                    i += 1
                ast.parse("\n".join(block), filename=path.name)
                checked += 1
            i += 1
    assert checked >= 2


def test_drac_exported_requirements_match_key_pins() -> None:
    train_off = (REPO / "drac_envs" / "requirements-train-offline.txt").read_text("utf-8")
    score_off = (REPO / "drac_envs" / "requirements-score-offline.txt").read_text("utf-8")
    for pin in (
        "torch==2.8.0+cu126",
        "transformers==4.57.6",
        "trl==0.25.0",
        "peft==0.17.1",
        "numpy==2.4.6",
        "scipy==1.17.1",
    ):
        assert pin in train_off
    for pin in ("torch==2.9.1", "transformers==5.6.2", "radeval==2.2.2", "spacy==3.8.18"):
        assert pin in score_off


def test_main_gen_skips_push_on_slurm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Air-gapped Slurm compute nodes auto-skip git push even if --no-push was omitted."""
    pushed: list[str] = []
    monkeypatch.setenv("SLURM_JOB_ID", "999999")
    monkeypatch.setattr(main_gen, "push_all", lambda _r, ids: pushed.extend(ids))
    monkeypatch.setattr(main_gen.runs, "pin_code", lambda _repo=REPO: "a" * 40)
    monkeypatch.setattr(main_gen.manifest, "write_manifest", lambda *_a, **_k: None)
    monkeypatch.setattr(main_gen.manifest, "finalize_manifest", lambda *_a, **_k: None)
    monkeypatch.setattr(main_gen, "pick_models", lambda *_a, **_k: [])

    (tmp_path / "analysis").mkdir()
    (tmp_path / "runs").mkdir()
    args = SimpleNamespace(
        stage="V",
        gpus=["0"],
        f6_tag=None,
        no_score=True,
        score_from=None,
        fill_from=None,
        v_from=None,
        donor_map=None,
        no_probe=False,
        no_d055=False,
        allow_code_change=False,
        cap_inspected=False,
        no_push=False,
    )
    cfgs = {"A1": _cfg(), "Bt": _cfg()}
    main_gen.main_gen_job(cfgs, tmp_path, args)
    assert pushed == []

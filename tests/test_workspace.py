import subprocess

import pytest

from loopcutter.workspace import MARKER, WorkspaceError, find_workspace, init_workspace

DIRS = ("masters", "analysis", "manifests", "reports", "loops/aiff", "loops/wav", "stems")


def test_init_creates_scaffolding(tmp_path):
    ws = init_workspace(tmp_path / "ws")
    for sub in DIRS:
        assert (ws.root / sub).is_dir()
    assert (ws.root / MARKER).is_file() and "masters/" in (ws.root / ".gitignore").read_text()
    assert ws.setting("audio", "sample_rate") == 48000
    assert ws.tracks_csv == ws.root / "analysis" / "tracks.csv"
    assert ws.beats_dir == ws.root / "analysis" / "beats"


def test_init_is_idempotent_and_keeps_your_edits(tmp_path):
    ws = init_workspace(tmp_path)
    (ws.root / MARKER).write_text("[audio]\nsample_rate = 44100\n")
    (ws.root / ".gitignore").write_text("custom\n")
    again = init_workspace(tmp_path)
    assert again.setting("audio", "sample_rate") == 44100
    assert (again.root / ".gitignore").read_text() == "custom\n"


def test_init_refuses_inside_a_repo_with_a_remote(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "remote", "add", "origin", "https://example.com/x.git"], check=True)
    with pytest.raises(WorkspaceError, match="remote"):
        init_workspace(tmp_path / "ws")


def test_init_allows_a_repo_without_a_remote(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assert init_workspace(tmp_path).root == tmp_path.resolve()


def test_find_walks_up_and_returns_none_outside(tmp_path):
    init_workspace(tmp_path / "ws")
    deep = tmp_path / "ws" / "manifests" / "nested"
    deep.mkdir(parents=True)
    assert find_workspace(deep).root == (tmp_path / "ws").resolve()
    assert find_workspace(tmp_path) is None


def _configure(root, text):
    root.mkdir(parents=True, exist_ok=True)
    (root / MARKER).write_text(text)


def test_output_folders_default_to_inside_the_workspace(tmp_path):
    ws = init_workspace(tmp_path / "ws")
    assert (ws.masters, ws.loops, ws.stems) == (ws.root / "masters", ws.root / "loops", ws.root / "stems")
    assert ws.replaced_dir == ws.root / "masters" / ".replaced"


def test_paths_section_puts_masters_loops_and_stems_anywhere(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    root = tmp_path / "ws"
    _configure(root, f'[paths]\nmasters = "~/Music/masters"\nloops = "{tmp_path}/sound/loops"\nstems = "kept/stems"\n')
    ws = find_workspace(root)
    assert ws.masters == (tmp_path / "home" / "Music" / "masters").resolve()
    assert ws.loops == (tmp_path / "sound" / "loops").resolve()
    assert ws.stems == (root / "kept" / "stems").resolve()          # relative to the workspace
    assert ws.manifests == root.resolve() / "manifests"              # notes stay with the workspace


def test_replaced_masters_follow_the_configured_masters_folder(tmp_path):
    root = tmp_path / "ws"
    _configure(root, f'[paths]\nmasters = "{tmp_path}/sound/masters"\n\n[prep]\nreplaced_dir = "masters/.replaced"\n')
    assert find_workspace(root).replaced_dir == (tmp_path / "sound" / "masters" / ".replaced").resolve()
    _configure(root, f'[paths]\nmasters = "{tmp_path}/sound/masters"\n\n[prep]\nreplaced_dir = "{tmp_path}/kept"\n')
    assert find_workspace(root).replaced_dir == (tmp_path / "kept").resolve()
    _configure(root, f'[paths]\nmasters = "{tmp_path}/sound/masters"\n\n[prep]\nreplaced_dir = "kept/old"\n')
    assert find_workspace(root).replaced_dir == root.resolve() / "kept" / "old"      # other relative values: the root


def test_init_makes_the_configured_folders_and_no_empty_decoys(tmp_path):
    root = tmp_path / "ws"
    _configure(root, f'[paths]\nmasters = "{tmp_path}/sound/masters"\nloops = "{tmp_path}/sound/loops"\n')
    ws = init_workspace(root)
    assert (tmp_path / "sound" / "masters").is_dir() and (tmp_path / "sound" / "loops" / "aiff").is_dir()
    assert (tmp_path / "sound" / "loops" / "wav").is_dir() and (root / "stems").is_dir()
    assert not (root / "masters").exists() and not (root / "loops").exists()
    assert (root / "manifests").is_dir() and ws.masters == (tmp_path / "sound" / "masters").resolve()


@pytest.mark.parametrize("name", ["masters", "loops", "stems"])
def test_an_output_folder_inside_a_repo_with_a_remote_is_refused(tmp_path, name):
    public = tmp_path / "public"
    subprocess.run(["git", "init", "-q", str(public)], check=True)
    subprocess.run(["git", "-C", str(public), "remote", "add", "origin", "https://example.com/x.git"], check=True)
    root = tmp_path / "ws"
    _configure(root, f'[paths]\n{name} = "{public}/{name}"\n')
    with pytest.raises(WorkspaceError, match="remote"):
        find_workspace(root)
    with pytest.raises(WorkspaceError, match="remote"):
        init_workspace(root)


def test_the_remote_check_refuses_when_git_cannot_answer(tmp_path, monkeypatch):
    import loopcutter.workspace as workspace

    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    real = subprocess.run
    monkeypatch.setattr(workspace.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 128, "", "fatal: detected dubious ownership") if cmd[:1] == ["git"] else real(cmd, **kw))
    root = tmp_path / "ws"
    _configure(root, f'[paths]\nmasters = "{repo}/masters"\n')
    with pytest.raises(WorkspaceError, match="can't tell"):
        find_workspace(root)


@pytest.mark.parametrize("text", ['paths = "x"\n', '[paths]\nmasters = 5\n'])
def test_a_malformed_paths_setting_is_an_error(tmp_path, text):
    root = tmp_path / "ws"
    _configure(root, text)
    with pytest.raises(WorkspaceError, match=r"\[paths\]"):
        find_workspace(root)

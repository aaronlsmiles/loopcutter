"""Workspaces: private working data kept outside the tool's repository.

A workspace is any folder containing loopcutter.toml. Commands find it the way
git finds a repository, by walking up from the current directory. A workspace
may never sit inside a repository that has a remote: it holds private data.
Its sound (masters, loops, stems) lives inside it unless [paths] in loopcutter.toml
puts it elsewhere, for example in a music library; the same rule applies there.
"""

from __future__ import annotations

import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

MARKER = "loopcutter.toml"
DIRS = ("masters", "analysis", "manifests", "reports", "loops/aiff", "loops/wav", "stems")
NOTE_DIRS = ("analysis", "manifests", "reports")
SOUND_DIRS = ("masters", "loops", "stems")

DEFAULT_CONFIG = """\
# loopcutter workspace. Everything in this folder is private working data.

[audio]
sample_rate = 48000     # rate of the working masters; a cut never resamples
subtype = "PCM_24"
headroom_db = 3.0       # taken off every master, so overs from decoding and resampling don't clip

[sources]
paths = []              # folders or files that `loopcutter prep` reads by default

[paths]                 # where the sound goes; leave these out to keep it in this folder
# masters = "~/Music/loopcutter/masters"
# loops = "~/Music/loopcutter/loops"
# stems = "~/Music/loopcutter/stems"

[prep]
replaced_dir = "masters/.replaced"   # a copy of a lossy-built master is kept here when a lossless copy replaces it

[snap]
max_shift_ms = 60       # refuse to move a start further than this

[marking]
app = "rekordbox"       # rekordbox | rekordbox-xml | serato
playlist = ""           # the playlist that holds your masters
"""

GITIGNORE = ("masters/\nloops/\nstems/\nanalysis/beats/\n"
             "*.wav\n*.aif\n*.aiff\n*.flac\n*.mp3\n*.m4a\n.DS_Store\n")


class WorkspaceError(RuntimeError):
    """Raised when a workspace can't be created or found safely."""


@dataclass(frozen=True)
class Workspace:
    root: Path
    config: dict = field(default_factory=dict)

    def _sound(self, name: str) -> Path:
        configured = self.config.get("paths", {}).get(name)
        return _resolve(self.root, configured) if configured else self.root / name

    @property
    def masters(self) -> Path:
        return self._sound("masters")

    @property
    def replaced_dir(self) -> Path:
        value = self.setting("prep", "replaced_dir")
        if not value:
            return self.masters / ".replaced"
        path = Path(value).expanduser()
        if path.is_absolute():
            return path
        if path.parts[0] == "masters":           # "masters/..." means inside the masters folder, wherever it is
            return self.masters.joinpath(*path.parts[1:])
        return self.root / path

    @property
    def tracks_csv(self) -> Path:
        return self.root / "analysis" / "tracks.csv"

    @property
    def beats_dir(self) -> Path:
        return self.root / "analysis" / "beats"

    @property
    def manifests(self) -> Path:
        return self.root / "manifests"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def loops(self) -> Path:
        return self._sound("loops")

    @property
    def stems(self) -> Path:
        return self._sound("stems")

    def setting(self, section: str, key: str, default=None):
        return self.config.get(section, {}).get(key, default)


def _resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def load_workspace(root: str | Path) -> Workspace:
    root = Path(root).expanduser().resolve()
    with (root / MARKER).open("rb") as handle:
        ws = Workspace(root=root, config=tomllib.load(handle))
    paths = ws.config.get("paths", {})
    if not isinstance(paths, dict):
        raise WorkspaceError("[paths] in loopcutter.toml must be a section, with masters, loops and stems under it")
    for name, value in paths.items():
        if name in SOUND_DIRS and not isinstance(value, str):
            raise WorkspaceError(f"[paths] {name} must be a folder path in quotes, not {value!r}")
    for name in SOUND_DIRS:
        if ws.config.get("paths", {}).get(name):
            repo = _repo_with_remote(getattr(ws, name))
            if repo is not None:
                raise WorkspaceError(f"[paths] {name} = {getattr(ws, name)} is inside {repo}, a git repository "
                                     "with a remote; the sound is private, so put it somewhere else")
    return ws


def find_workspace(start: str | Path | None = None) -> Workspace | None:
    here = Path(start or Path.cwd()).expanduser().resolve()
    for candidate in (here, *here.parents):
        if (candidate / MARKER).is_file():
            return load_workspace(candidate)
    return None


def _repo_with_remote(path: Path) -> Path | None:
    for candidate in (path, *path.parents):
        if (candidate / ".git").exists():
            answer = subprocess.run(["git", "-C", str(candidate), "remote"], capture_output=True, text=True)
            if answer.returncode != 0:          # unknown is treated as unsafe: the folder holds private audio
                raise WorkspaceError(f"can't tell whether {candidate} has a remote "
                                     f"(git said: {answer.stderr.strip()}); fix that or use another folder")
            return candidate if answer.stdout.strip() else None
    return None


def init_workspace(root: str | Path) -> Workspace:
    root = Path(root).expanduser().resolve()
    repo = _repo_with_remote(root)
    if repo is not None:
        raise WorkspaceError(f"{root} is inside {repo}, a git repository with a remote; "
                             "a workspace holds private data, so put it somewhere else")
    root.mkdir(parents=True, exist_ok=True)
    for name, text in ((MARKER, DEFAULT_CONFIG), (".gitignore", GITIGNORE)):
        if not (root / name).exists():
            (root / name).write_text(text, encoding="utf-8")
    ws = load_workspace(root)
    for folder in (*(root / sub for sub in NOTE_DIRS), ws.masters, ws.loops / "aiff", ws.loops / "wav", ws.stems):
        folder.mkdir(parents=True, exist_ok=True)
    return ws

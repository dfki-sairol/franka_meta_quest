"""Named joint poses to drive to or make the home instead of the teleop config's home_joints
(for a client that offers saved homes; file: config/home_poses.yaml of the workspace).

Stored in a YAML file (one entry per name, 7 joints per arm namespace):

    poses:
      - name: above the cup
        created: '2026-10-01T14:32:10'
        joints:
          franka_left: [0.0, -0.78, 0.0, -2.36, 0.0, 1.57, 0.78]
          franka_right: [...]
"""
import datetime
import pathlib
import threading

import numpy as np
import yaml

# FR3 joint position limits (rad); a pose closer than LIMIT_MARGIN to one is refused
FR3_LIMITS = np.array([
    [-2.7437, 2.7437], [-1.7837, 1.7837], [-2.9007, 2.9007], [-3.0421, -0.1518],
    [-2.8065, 2.8065], [0.5445, 4.5169], [-3.0159, 3.0159]])
LIMIT_MARGIN = 0.05
# Home target name for the teleop config's home (not a saved pose)
DEFAULT_HOME = 'Default (teleop config)'


def check_joints(q) -> np.ndarray:
    """The 7 joints as an array; ValueError if malformed or within LIMIT_MARGIN of an FR3 limit."""
    q = np.array([float(v) for v in q], dtype=float)
    if q.shape != (7,) or not np.all(np.isfinite(q)):
        raise ValueError(f'expected 7 finite joint values, got {q.tolist()}')
    lo, hi = FR3_LIMITS[:, 0] + LIMIT_MARGIN, FR3_LIMITS[:, 1] - LIMIT_MARGIN
    bad = [f'joint{i + 1}={v:.3f} (limits {l:.3f}..{h:.3f})'
           for i, (v, l, h) in enumerate(zip(q, FR3_LIMITS[:, 0], FR3_LIMITS[:, 1])) if not lo[i] <= v <= hi[i]]
    if bad:
        raise ValueError(f'too close to a joint limit: {", ".join(bad)}')
    return q


class HomePoseStore:
    """Thread-safe; every change is written to the file right away."""

    def __init__(self, path: pathlib.Path, logger=None):
        self.path = pathlib.Path(path)
        self.logger = logger
        self._lock = threading.Lock()
        self._poses: dict[str, dict] = {}  # name -> {'created': str, 'joints': {ns: np.ndarray}}
        self._load()

    def _load(self):
        if not self.path.is_file():
            return
        with open(self.path) as f:
            data = yaml.safe_load(f) or {}
        for entry in data.get('poses') or []:
            try:
                name = str(entry['name']).strip()
                joints = {str(ns): check_joints(q) for ns, q in entry['joints'].items()}
                if not name or not joints:
                    raise ValueError('empty name or no joints')
            except Exception as e:  # a hand-edited bad entry is skipped, never driven to
                if self.logger:
                    self.logger.error(f'Skipping saved home pose {entry!r} in {self.path}: {e}')
                continue
            self._poses[name] = {'created': str(entry.get('created', '')), 'joints': joints}

    def _write(self):
        data = {'poses': [{'name': n, 'created': p['created'],
                           'joints': {ns: [round(float(v), 6) for v in q] for ns, q in p['joints'].items()}}
                          for n, p in self._poses.items()]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(yaml.safe_dump(data, sort_keys=False))
        tmp.replace(self.path)

    def names(self, arms=None) -> list[str]:
        """Saved names, oldest first; with arms, only poses that have joints for all of them."""
        with self._lock:
            return [n for n, p in self._poses.items() if arms is None or all(a in p['joints'] for a in arms)]

    def entries(self) -> list[dict]:
        """name, created and the arm namespaces of every saved pose, oldest first."""
        with self._lock:
            return [{'name': n, 'created': p['created'], 'arms': sorted(p['joints'])} for n, p in self._poses.items()]

    def get(self, name: str) -> dict | None:
        with self._lock:
            p = self._poses.get(name)
            return None if p is None else {ns: q.copy() for ns, q in p['joints'].items()}

    def save(self, name: str, joints: dict) -> None:
        """ValueError for an empty or taken name or invalid joints."""
        name = name.strip()
        if not name:
            raise ValueError('enter a name')
        checked = {}
        for ns, q in joints.items():
            try:
                checked[ns] = check_joints(q)
            except ValueError as e:
                raise ValueError(f'{ns}: {e}') from None
        if not checked:
            raise ValueError('no joints')
        with self._lock:
            if name in self._poses:
                raise ValueError(f"'{name}' exists already: delete it first or choose another name")
            self._poses[name] = {'created': datetime.datetime.now().isoformat(timespec='seconds'),
                                 'joints': checked}
            try:
                self._write()
            except Exception:
                del self._poses[name]
                raise

    def delete(self, name: str) -> bool:
        with self._lock:
            entry = self._poses.pop(name, None)
            if entry is None:
                return False
            try:
                self._write()
            except Exception:
                self._poses[name] = entry
                raise
            return True

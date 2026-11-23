"""Joint-space homing of one arm through the safety node's command/joint_position input.

JointHome drives all seven joints from where the arm is to a target along one synchronized
minimum-jerk trajectory (all joints arrive together, the fastest one peaking at max_speed) and
streams it as absolute joint positions. The safety node checks every target against the
measured joints, ramps between targets, keeps the IK node on the current pose while it is driven
this way and, 0.25 s after the last target, hands control back to the IK. Stopping is therefore
just no longer publishing. (command/joint_velocity has no such hand-back: the IK would pull the
arm back to its old target afterwards.)

The default target is home_joints of the arm's teleop config (franka_meta_quest/config/
teleop_<side>.yaml: home_joints, home_joint_max_speed, home_joint_min_duration), the one place
used by the teleop's B, the policy client's H and the studio's Home; save_home_joints() writes it.
start(target) takes any other 7-joint target, e.g. a saved pose of home_poses.HomePoseStore.

    python -m franka_meta_quest.joint_home     # prints the current joints of both arms
"""
import datetime
import re
import threading
from pathlib import Path
from typing import Callable

import numpy as np
import yaml
from sensor_msgs.msg import JointState

from franka_custom_msgs.msg import FIJKDebug
from franka_meta_quest.home_poses import check_joints

RATE_HZ = 50.0             # faster than the safety node's target ramp (cmd_joint_target_dt, 30 Hz)
HOLD_S = 0.5               # the target is held this long after the trajectory, so the arm settles
MAX_DEVIATION = 0.2        # rad, measured vs planned: abort (the safety node ignores targets > 0.3)
START_GAP_MARGIN = 0.05    # rad on top of a joint's commanded-vs-measured gap at the start (see start())
STALE_S = 0.25             # joint states (and commanded joints) older than this count as missing
DEFAULT_MAX_SPEED = 0.15   # rad/s
DEFAULT_MIN_DURATION = 1.5 # s


def teleop_config_path(ns: str) -> Path | None:
    """franka_meta_quest's teleop_<side>.yaml for the arm namespace (franka_right -> right)."""
    try:
        from ament_index_python.packages import get_package_share_directory
        share = Path(get_package_share_directory('franka_meta_quest'))
    except Exception:
        return None
    side = ns.strip('/').rsplit('_', 1)[-1]
    path = share / 'config' / f'teleop_{side}.yaml'
    return path if path.is_file() else None


def load_home(ns: str, config: dict | None = None) -> dict | None:
    """{joints, max_speed, min_duration} from config (a teleop config dict) or else the arm's
    teleop config; None without home_joints. ValueError for invalid values."""
    if config is None:
        path = teleop_config_path(ns)
        if path is None:
            return None
        config = yaml.safe_load(path.read_text()) or {}
    if config.get('home_joints') is None:
        return None
    home = {'joints': check_joints(config['home_joints']),
            'max_speed': float(config.get('home_joint_max_speed', DEFAULT_MAX_SPEED)),
            'min_duration': float(config.get('home_joint_min_duration', DEFAULT_MIN_DURATION))}
    if home['max_speed'] <= 0.0:
        raise ValueError('home_joint_max_speed must be > 0')
    return home


def save_home_joints(ns: str, joints, path: Path | None = None) -> Path:
    """Writes home_joints into the arm's teleop config, keeping its comments and every other key:
    the home_joints entry is replaced (or appended). The source file is written, not the installed
    link to it. Returns that file; the file is left unchanged on any error."""
    q = check_joints(joints)
    path = path or teleop_config_path(ns)
    if path is None:
        raise FileNotFoundError(f'no teleop config for {ns}')
    path = Path(path).resolve()
    original = path.read_text()
    stamp = datetime.datetime.now().isoformat(timespec='seconds')
    entry = f"home_joints: [{', '.join(f'{v:.4f}' for v in q)}]   # joint1..7 [rad], saved {stamp}\n"
    lines = original.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if re.match(r'home_joints\s*:', line)), None)
    if start is None:
        if lines and not lines[-1].endswith('\n'):
            lines[-1] += '\n'
        lines += ['\n', "# Joint-space home: where B, the studio's Home and the client's H drive this arm\n",
                  entry]
    else:
        end = start + 1   # a block list (`home_joints:` then `  - ...` lines) goes as well
        while end < len(lines) and re.match(r'\s+(-|\S)', lines[end]) and lines[end].strip():
            end += 1
        lines[start:end] = [entry]
    text = ''.join(lines)
    written = (yaml.safe_load(text) or {}).get('home_joints')
    if written is None or not np.allclose(written, np.round(q, 4)):
        raise ValueError(f'{path}: home_joints would not read back as written; left unchanged')
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text)
    tmp.replace(path)
    return path


class JointHome:
    """Joint homing of one arm. Thread-safe; runs on its own timer of the given node.

    home: load_home()'s dict, or None (then start() needs an explicit target and the default
    speed limits apply). on_done(ok, message) is called from the timer when a homing ends by
    itself (reached, or aborted by a check), not after stop(): whoever stopped it knows.
    """

    def __init__(self, node, ns: str, home: dict | None = None, callback_group=None,
                 on_done: Callable[[bool, str], None] | None = None):
        self.node = node
        self.arm = ns.strip('/')
        self.ns = '/' + self.arm
        self.home = home
        self.on_done = on_done
        self.joint_names = [f'{self.arm}_fr3_joint{i}' for i in range(1, 8)]
        self.message = ''
        self._lock = threading.Lock()
        self._q = None              # measured joints (franka/joint_states)
        self._q_time = 0.0
        self._q_cmd = None          # the safety node's commanded joints (fijk_debug q_target)
        self._q_cmd_time = 0.0
        self._traj = None
        self._pub = node.create_publisher(JointState, self.ns + '/command/joint_position', 1)
        node.create_subscription(JointState, self.ns + '/franka/joint_states', self._on_joints, 1,
                                 callback_group=callback_group)
        node.create_subscription(FIJKDebug, self.ns + '/fijk_debug', self._on_fijk, 1,
                                 callback_group=callback_group)
        node.create_timer(1.0 / RATE_HZ, self._tick, callback_group=callback_group)

    # ---- state ------------------------------------------------------------------------------

    def _now(self) -> float:
        return self.node.get_clock().now().nanoseconds * 1e-9

    def _on_joints(self, msg: JointState) -> None:
        try:
            q = np.array([msg.position[msg.name.index(n)] for n in self.joint_names], dtype=float)
        except ValueError:
            return
        with self._lock:
            self._q, self._q_time = q, self._now()

    def _on_fijk(self, msg: FIJKDebug) -> None:
        if len(msg.q_target) == 7:
            with self._lock:
                self._q_cmd, self._q_cmd_time = np.array(msg.q_target, dtype=float), self._now()

    def measured(self) -> np.ndarray | None:
        """The measured joints, or None while there are no fresh joint states."""
        with self._lock:
            fresh = self._q is not None and self._now() - self._q_time < STALE_S
            return self._q.copy() if fresh else None

    @property
    def active(self) -> bool:
        with self._lock:
            return self._traj is not None

    # ---- control ----------------------------------------------------------------------------

    def start(self, target=None) -> bool:
        """Plans from the commanded joints (jump-free; the measured ones without fijk_debug) to
        target (default: the home joints). False, with the reason in message, if it cannot."""
        if target is None and self.home is None:
            return self._refuse('no home_joints configured')
        try:
            q1 = self.home['joints'] if target is None else check_joints(target)
        except ValueError as e:
            return self._refuse(f'invalid target: {e}')
        now = self._now()
        with self._lock:
            q_meas = self._q.copy() if self._q is not None and now - self._q_time < STALE_S else None
            q_cmd = self._q_cmd.copy() if self._q_cmd is not None and now - self._q_cmd_time < STALE_S else None
        if q_meas is None:
            return self._refuse('no joint states')
        q0 = q_cmd if q_cmd is not None else q_meas
        max_speed = self.home['max_speed'] if self.home else DEFAULT_MAX_SPEED
        min_duration = self.home['min_duration'] if self.home else DEFAULT_MIN_DURATION
        dist = float(np.abs(q1 - q0).max())
        # Minimum jerk peaks at 1.875x the average speed.
        T = max(1.875 * dist / max_speed, min_duration)
        # A joint the arm cannot follow (pressed against a limit or an obstacle) has its command
        # held max_spring_stretch (0.2) off the measured one by the safety node, i.e. the plan
        # starts MAX_DEVIATION away: allow such a joint its starting gap, but no more.
        tol = np.maximum(MAX_DEVIATION, np.abs(q_meas - q0) + START_GAP_MARGIN)
        with self._lock:
            self._traj = {'q0': q0, 'q1': q1, 't0': now, 'T': T, 'tol': tol}
        self.message = f'{self.arm}: homing, max joint distance {dist:.2f} rad, {T:.1f} s.'
        self.node.get_logger().info(self.message)
        return True

    def stop(self, reason: str = 'stopped') -> None:
        """Aborts a running homing; the safety node hands back to the IK by itself."""
        self._finish(False, f'homing {reason}', notify=False)

    def _refuse(self, reason: str) -> bool:
        self.message = f'{self.arm}: {reason}, not homing.'
        self.node.get_logger().warning(self.message)
        return False

    def _finish(self, ok: bool, message: str, traj=None, notify: bool = True) -> None:
        """Ends the homing (only `traj`, if given, so a newer start() is not cut short)."""
        with self._lock:
            if self._traj is None or (traj is not None and self._traj is not traj):
                return
            self._traj = None
        self.message = f'{self.arm}: {message}.'
        if ok:
            self.node.get_logger().info(self.message)
        else:
            self.node.get_logger().warning(self.message)
        if notify and self.on_done is not None:
            self.on_done(ok, self.message)

    def _tick(self) -> None:
        now = self._now()
        with self._lock:
            traj = self._traj
            q = self._q.copy() if self._q is not None else None
            stale = q is None or now - self._q_time > STALE_S
        if traj is None:
            return
        if stale:
            self._finish(False, 'aborted: joint states stopped', traj)
            return
        t = now - traj['t0']
        tau = min(max(t / traj['T'], 0.0), 1.0)
        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        q_ref = traj['q0'] + (traj['q1'] - traj['q0']) * s
        dev = np.abs(q - q_ref)
        if np.any(dev > traj['tol']):
            j = int(np.argmax(dev - traj['tol']))
            self._finish(False, f'aborted: the arm does not follow, joint{j + 1} is {dev[j]:.3f} rad off '
                                f'the plan (limit {traj["tol"][j]:.3f}; moved by something else?)', traj)
            return
        msg = JointState()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = list(self.joint_names)
        msg.position = [float(v) for v in q_ref]
        self._pub.publish(msg)
        if t >= traj['T'] + HOLD_S:
            err = np.degrees(np.abs(traj['q1'] - q).max())
            self._finish(True, f'reached home (max joint error {err:.2f} deg)', traj)


def main() -> None:
    """Prints the measured joints of both arms as home_joints lines for the teleop configs."""
    import time

    import rclpy
    rclpy.init()
    node = rclpy.create_node('joint_home_capture')
    homes = {ns: JointHome(node, ns) for ns in ('franka_right', 'franka_left')}
    t0 = time.time()
    while time.time() - t0 < 3.0 and any(h.measured() is None for h in homes.values()):
        rclpy.spin_once(node, timeout_sec=0.1)
    for ns, h in homes.items():
        q = h.measured()
        print(f'{ns}: ' + ('no joint states' if q is None else
                           f"home_joints: [{', '.join(f'{v:.4f}' for v in q)}]   # joint1..7 [rad]"))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

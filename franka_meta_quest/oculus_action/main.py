#!/usr/bin/env python3
import numpy as np
from scipy.spatial.transform import Rotation

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rcl_interfaces.msg import SetParametersResult
from geometry_msgs.msg import PoseStamped, TransformStamped, Point, Quaternion
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from tf2_ros import TransformBroadcaster
from franka_custom_msgs.msg import FMQDebug, FIJKDebug
from franka_custom_msgs.srv import SetPoseStamped
from std_srvs.srv import Trigger
from omegaconf import OmegaConf

from franka_meta_quest.joint_home import DEFAULT_MAX_SPEED, DEFAULT_MIN_DURATION, JointHome, load_home

# crisp related packages
from crisp_py.robot import make_robot
from crisp_py.gripper import make_gripper

try:
    from .oculus_controller import VRPolicy
    from .transformations import euler_to_quat
except:
    from oculus_controller import VRPolicy
    from transformations import euler_to_quat


def load_home_pose(config):
    """(position, unit quaternion x y z w) of the config's home_pose, or (None, None) if it has
    no valid one."""
    home = config.get('home_pose')
    if home is None:
        return None, None
    try:
        pos = np.array([float(v) for v in home['position']], dtype=float)
        quat = np.array([float(v) for v in home['orientation']], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None, None
    norm = float(np.linalg.norm(quat)) if quat.shape == (4,) else 0.0
    if pos.shape != (3,) or not np.isfinite(pos).all() or not np.isfinite(norm) or norm < 1e-6:
        return None, None
    return pos, quat / norm


class CartesianPosePublisher(Node):
    def __init__(self):
        super().__init__('meta_quest')

        self.ns = self.get_namespace()
        if self.ns == '/':
            self.ns = ''
        self.declare_parameter('base_frame', 'base')
        
        # ROS 2 Parameters
        self.declare_parameter('teleop_config', '')
        config_path = self.get_parameter('teleop_config').get_parameter_value().string_value
        
        # Load OmegaConf
        if config_path:
            self.config = OmegaConf.load(config_path)
            self.get_logger().info(f'Loaded teleop config from: {config_path}')
        else:
            self.get_logger().warn('No teleop_config provided, using defaults.')
            self.config = OmegaConf.create({
                "right_controller": True,
                "max_lin_vel": 0.5,
                "max_rot_vel": 1.0,
                "max_gripper_vel": 1.0,
                "spatial_coeff": 1.0,
                "pos_action_gain": 1.0,
                "rot_action_gain": 1.0,
                "gripper_action_gain": 1.0,
                "rmat_reorder": [-2, -1, -3, 4],
                "base_frame": "world",
                "ee_frame": "rh_p12_rn_grasp_point",
                "target_joint_topic": "internal/target_joint",
                "target_pose_topic": "internal/target_pose"
            })

        self.base_frame = self.config.base_frame

        # B (held) drives this arm to its own Cartesian home_pose (teleop config, base_frame). No
        # fallback: the hardcoded target used before sent both arms to the same point.
        self.home_pos, self.home_quat = load_home_pose(self.config)
        if self.home_pos is None:
            self.get_logger().warn('No valid home_pose in the teleop config: B (home) is disabled.')
        else:
            self.get_logger().info(f'Home (B): position {self.home_pos.tolist()}, '
                                   f'orientation {self.home_quat.round(4).tolist()} in {self.base_frame}')

        # Joint-space home, preferred by B over home_pose: home_joints of the teleop config (see
        # franka_meta_quest/joint_home.py), declared as parameters so Franka Studio can change it
        # while this runs (ros2 param set <node> home_joints "[...]"; [] goes back to home_pose).
        try:
            home = load_home(self.ns, OmegaConf.to_container(self.config, resolve=True))
        except ValueError as e:
            self.get_logger().error(f'Invalid home_joints in the teleop config ({e}); B uses home_pose.')
            home = None
        self.declare_parameter('home_joints', home['joints'].tolist() if home else Parameter.Type.DOUBLE_ARRAY)
        self.declare_parameter('home_joint_max_speed', home['max_speed'] if home else DEFAULT_MAX_SPEED)
        self.declare_parameter('home_joint_min_duration', home['min_duration'] if home else DEFAULT_MIN_DURATION)
        self.joint_home = JointHome(self, self.ns, home) if self.ns else None
        self._b_joint_homing = False   # the current B press started a joint homing
        self.add_on_set_parameters_callback(self._on_set_home_params)
        if home is not None:
            self.get_logger().info(f'Joint home (B): {home["joints"].round(4).tolist()}')

        # override the ee_frame from franka_launch config or the root ws
        self.declare_parameter('end_effector_frame', '')
        end_effector_frame_override = self.get_parameter('end_effector_frame').get_parameter_value().string_value
        if end_effector_frame_override:
            self.end_effector_frame = end_effector_frame_override
        else:
            self.end_effector_frame = "grasp_point"
            # Adjust frames for namespace
            if self.ns:
                self.end_effector_frame = self.ns[1:] + '_' + self.end_effector_frame

        # High-level CRISP Robot Client
        self.robot = make_robot(
            "fr3", 
            node=self, 
            target_joint_topic=self.config.target_joint_topic, 
            target_pose_topic=self.config.target_pose_topic,
            namespace=self.ns[1:] if self.ns else "",
            use_prefix=True,
            base_frame=self.base_frame,
            target_frame=self.end_effector_frame,
            use_tf_pose=True,
            spin_node=False
        )
        
        self.fijk_subscriber_ = self.create_subscription(FIJKDebug, self.ns + '/fijk_debug', self.fijk_callback, 1)

        self.target_pose_client_ = self.create_client(SetPoseStamped, self.ns + '/target_pose')
        self.gripper_publisher_ = self.create_publisher(JointTrajectory, self.ns + '/gripper/gripper_controller/joint_trajectory', 1)
        
        # Gripper Control Mode (Read from Robot Description Config)
        self.declare_parameter('robot_config', '')
        robot_config_path = self.get_parameter('robot_config').get_parameter_value().string_value
        
        self.gripper_type = 'rh_p12_rn_a' # Default fallback
        if robot_config_path:
            try:
                rb_conf = OmegaConf.load(robot_config_path)
                self.gripper_type = rb_conf.robot_config.gripper_type
                self.get_logger().info(f'Detected gripper type: {self.gripper_type} from {robot_config_path}')
            except Exception as e:
                self.get_logger().error(f'Failed to load robot_config: {e}')

        if self.gripper_type == 'franka_default':
            self.get_logger().info("Initializing Franka gripper using crisp_py...")
            self.gripper = make_gripper(
                "gripper_franka", 
                node=self, 
                namespace=self.ns[1:] if self.ns else "",
                spin_node=False,
                min_value=0.0,
                max_value=0.039,
                joint_state_topic="franka_gripper/joint_states",
                command_topic="franka_gripper/gripper_action",
                use_gripper_command_action=True,
                max_effort=100.0,
                max_delta=0.15
            )
            self.last_gripper_state = False  # False = Open, True = Closed
            self._gripper_opened = False     # Will open once on first ready tick
            self._trigger_pressed_last_tick = False # Used for toggle logic

        else:
            self.gripper = None
        
        # VR Policy Control
        self.controller = VRPolicy(
            right_controller=self.config.right_controller, 
            max_lin_vel=self.config.max_lin_vel,
            max_rot_vel=self.config.max_rot_vel,
            max_gripper_vel=self.config.max_gripper_vel,
            spatial_coeff=self.config.spatial_coeff,
            pos_action_gain=self.config.pos_action_gain,
            rot_action_gain=self.config.rot_action_gain,
            gripper_action_gain=self.config.gripper_action_gain,
            rmat_reorder=self.config.rmat_reorder,
        )
        self.debug_publisher_ = self.create_publisher(FMQDebug, self.ns + '/mq_debug', 1)
        # TODO: add YAML
        self.timer = self.create_timer(1.0 / 50, self.timer_callback)

        self.tf_broadcaster = TransformBroadcaster(self)
        self.init_transform = None

        self.latest_cmd_pos = None
        self.latest_cmd_quat = None
        self.latest_actual_pos = None
        self.latest_actual_quat = None

        self.controller.reset_state()
        
        # Service Clients for Data Collection
        self.cli_rec = self.create_client(Trigger, '/data_collector/record_data_trigger')
        self.reset_home = self.create_client(Trigger, '~/reset_home')
        
        # State tracking for buttons
        self.last_buttons = {"A": False, "B": False, "X": False, "Y": False}

        self.get_logger().info('VR Teleop Node (CRISP-ready) started.')

    def fijk_callback(self, msg):
        """Continuously caches the exact mathematical target the C++ node is holding."""
        self.latest_cmd_pos = np.array([msg.cmd_pose.position.x, msg.cmd_pose.position.y, msg.cmd_pose.position.z])
        self.latest_cmd_quat = np.array([
            msg.cmd_pose.orientation.x, 
            msg.cmd_pose.orientation.y, 
            msg.cmd_pose.orientation.z, 
            msg.cmd_pose.orientation.w
        ])
        self.latest_actual_pos = np.array(
            [msg.actual_pose.position.x, msg.actual_pose.position.y, msg.actual_pose.position.z]
        )
        self.latest_actual_quat = np.array([
            msg.actual_pose.orientation.x,
            msg.actual_pose.orientation.y,
            msg.actual_pose.orientation.z,
            msg.actual_pose.orientation.w
        ])

    def call_service_async(self, client, name):
        # Never block here: this runs inside the 50 Hz timer on the node's only executor
        # thread, so a wait_for_service on a missing service stalls every other callback.
        if not client.service_is_ready():
            self.get_logger().warn(f'Service {name} not available - skipped', throttle_duration_sec=5.0)
            return
        self.get_logger().info(f'Calling {name}...')
        req = Trigger.Request()
        future = client.call_async(req)
        # We don't block waiting for result to avoid freezing the loop

    def _get_current_robot_state(self):
        """Fetch current cartesian and gripper state of the real robot using crisp_py"""
        try:
            if not self.robot.is_ready():
                return False, None
            
            pose = self.robot.end_effector_pose
            robot_state_dict = {
                "cartesian_position": pose.position,
                "cartesian_rotation": pose.orientation.as_quat(), # Convert to [x,y,z,w]
                "gripper_position": self.robot.joint_values[7] if self.robot.nq > 7 else 0.0
            }
            return True, robot_state_dict
        except Exception as e:
            self.get_logger().debug(f"Robot state not yet available: {e}")
            return False, None

    def to_ros_point(self, p):
        ros_point = Point()
        ros_point.x = float(p[0])
        ros_point.y = float(p[1])
        ros_point.z = float(p[2])
        return ros_point

    def to_ros_quat(self, q):
        ros_quat = Quaternion()
        ros_quat.x = float(q[0])
        ros_quat.y = float(q[1])
        ros_quat.z = float(q[2])
        ros_quat.w = float(q[3])
        return ros_quat

    def _apply_safety_shields(self, target_pos, target_quat, controller_action_info):
        movement_enabled = controller_action_info["movement_enabled"]
        vr_pos = controller_action_info["vr_pos"]

        if not movement_enabled:
            self.last_raw_target = None # Reset raw tracker on button release
            return target_pos, target_quat

        # Determine tracking delta relative to original pressing point
        if self.last_raw_target is None or self.controller.last_target is None:
            self.last_raw_target = {"pos": vr_pos.copy(), "quat": target_quat.copy()}
            return self.controller.last_target["pos"], self.controller.last_target["quat"]

        # 1. OUTLIER REJECTION: Check instant jumps on the unscaled VR tracking offsets
        raw_pos_diff = vr_pos - self.last_raw_target["pos"]
        raw_pos_dist = np.linalg.norm(raw_pos_diff)

        # Always update the raw tracker memory so the headset can recover from glitches
        self.last_raw_target = {"pos": vr_pos.copy(), "quat": target_quat.copy()}
        
        # Max speeds (per 1/15th of a second)
        MAX_POS_STEP = 0.02   # 45 cm/s robot limit
        MAX_QUAT_STEP = 0.15  # 135 deg/s robot limit
        
        # Outlier Rejection: 0.04m per tick is very high for VR headset local motion
        if raw_pos_dist > 0.04:
            self.get_logger().warn(f"Dropped VR frame: impossible tracker jump ({raw_pos_dist:.3f}m > 0.04m)")
            # Keep robot safely exactly where it was previously commanded
            return self.controller.last_target["pos"], self.controller.last_target["quat"]

        # 2. DELTA CLAMPING: How far does the ROBOT need to move this tick?
        pos_diff = target_pos - self.controller.last_target["pos"]
        pos_dist = np.linalg.norm(pos_diff)

        # Linear Clamp (Trailing smoothly without warning spam)
        if pos_dist > MAX_POS_STEP:
            target_pos = self.controller.last_target["pos"] + (pos_diff / pos_dist) * MAX_POS_STEP

        # Slerp Clamp for quaternion
        current_quat = self.controller.last_target["quat"]
        dot = np.dot(current_quat, target_quat)
        if dot < 0.0:
            target_quat = -target_quat
            dot = -dot
        
        dot = np.clip(dot, -1.0, 1.0)
        theta_0 = np.arccos(dot)
        
        if theta_0 > MAX_QUAT_STEP:
            q3 = target_quat - current_quat * dot
            q3 = q3 / np.linalg.norm(q3)
            target_quat = current_quat * np.cos(MAX_QUAT_STEP) + q3 * np.sin(MAX_QUAT_STEP)
            target_quat = target_quat / np.linalg.norm(target_quat)

        return target_pos, target_quat

    def _handle_recording_triggers(self, controller_info):
        """Map controller buttons to ROS data collection services"""
        a_pressed = controller_info.get("success", False) # A or X
        b_pressed = controller_info.get("failure", False) # B or Y
        
        # Detect rising edge for A
        if a_pressed and not self.last_buttons["A"]: 
            self.call_service_async(self.cli_rec, 'Recording')

        if b_pressed and not self.last_buttons["B"]: 
            self.call_service_async(self.reset_home, 'Reset Home')

        self.last_buttons["A"] = a_pressed
        self.last_buttons["B"] = b_pressed
        
        return a_pressed, b_pressed

    def _on_set_home_params(self, params):
        """home_joints / home_joint_max_speed / home_joint_min_duration set at runtime: validated
        (FR3 limits) and applied to the next B press; [] for home_joints goes back to home_pose."""
        changed = {p.name: p.value for p in params
                   if p.name in ('home_joints', 'home_joint_max_speed', 'home_joint_min_duration')}
        if not changed:
            return SetParametersResult(successful=True)
        if self.joint_home is None:
            return SetParametersResult(successful=False, reason='this node has no arm namespace')
        current = self.joint_home.home or {}
        joints = changed['home_joints'] if 'home_joints' in changed else current.get('joints')
        joints = None if joints is None or len(joints) == 0 else [float(v) for v in joints]
        config = {
            'home_joints': joints,
            'home_joint_max_speed': changed.get('home_joint_max_speed',
                                                self.get_parameter('home_joint_max_speed').value),
            'home_joint_min_duration': changed.get('home_joint_min_duration',
                                                   self.get_parameter('home_joint_min_duration').value),
        }
        try:
            home = load_home(self.ns, config)
        except ValueError as e:
            return SetParametersResult(successful=False, reason=str(e))
        self.joint_home.home = home
        self.get_logger().info('Joint home (B): ' + (str(home['joints'].round(4).tolist()) if home
                                                     else 'none, B drives to home_pose'))
        return SetParametersResult(successful=True)

    def _joint_home_tick(self, b_held: bool) -> bool:
        """Starts the joint homing when B is pressed, stops it when B is released; True while B
        is held, when teleop must not publish Cartesian targets (they would take over again)."""
        if b_held and not self._b_joint_homing:
            self._b_joint_homing = True
            self.joint_home.start()   # once per press; a refusal is logged by JointHome
        elif not b_held and self._b_joint_homing:
            self._b_joint_homing = False
            self.joint_home.stop('B released')
        return b_held

    def _uses_joint_home(self) -> bool:
        return self.joint_home is not None and (self.joint_home.home is not None or self._b_joint_homing)

    def _compute_home_override(self, b_pressed):
        """Compute smooth homing trajectory if B is held; None without a home_pose."""
        if self.home_pos is None:
            return None
        target_pos = self.home_pos.copy()
        target_quat = self.home_quat.copy()

        # Use the last commanded pose as the starting point, or current physical state
        current_pos = None
        current_quat = None
        if self.controller.last_target is not None:
            current_pos = self.controller.last_target["pos"]
            current_quat = self.controller.last_target["quat"]
        elif self.controller.robot_state is not None:
            current_pos = self.controller.robot_state["pos"]
            current_quat = self.controller.robot_state["quat"]

        if current_pos is not None and current_quat is not None:
            # Distance calculation
            pos_diff = target_pos - current_pos
            pos_dist = np.linalg.norm(pos_diff)
            
            # Max speeds (per 1/15th of a second)
            MAX_LIN_SPEED = 0.10 # m/s
            MAX_ANG_SPEED = 0.2  # rad/s
            dt = 1.0 / 50.0
            max_pos_step = MAX_LIN_SPEED * dt
            max_quat_step = MAX_ANG_SPEED * dt
            
            # Linear step
            if pos_dist > max_pos_step:
                next_pos = current_pos + (pos_diff / pos_dist) * max_pos_step
            else:
                next_pos = target_pos

            # Slerp for quaternion
            dot = np.dot(current_quat, target_quat)
            if dot < 0.0:
                target_quat = -target_quat
                dot = -dot
            
            dot = np.clip(dot, -1.0, 1.0)
            theta_0 = np.arccos(dot)
            
            if theta_0 > max_quat_step:
                q3 = target_quat - current_quat * dot
                q3 = q3 / np.linalg.norm(q3)
                next_quat = current_quat * np.cos(max_quat_step) + q3 * np.sin(max_quat_step)
                next_quat = next_quat / np.linalg.norm(next_quat)
            else:
                next_quat = target_quat

            translation = next_pos
            rotation = next_quat
        else:
            translation = target_pos
            rotation = target_quat

        # Sync VR Policy internals so releasing B doesn't cause a Cartesian jump
        if self.controller.vr_state is not None:
            self.controller.robot_origin = {"pos": translation.copy(), "quat": rotation.copy()}
            self.controller.vr_origin = {
                "pos": self.controller.vr_state["pos"].copy(), 
                "quat": self.controller.vr_state["quat"].copy()
            }
        
        return translation, rotation

    def _publish_commands(self, translation, rotation, target_gripper):
        """Publish Cartesian Pose and Gripper Trajectory"""
        # Publish Pose
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
        msg.pose.position =  self.to_ros_point(translation)
        msg.pose.orientation = self.to_ros_quat(rotation)
        if self.target_pose_client_.service_is_ready():
            req = SetPoseStamped.Request()
            req.pose = msg
            self.target_pose_client_.call_async(req)
        else:
            self.get_logger().debug('Target pose service not ready, skipping command.')

        # Broadcast Target Pose TF for RViz
        t = TransformStamped()
        t.header.stamp = msg.header.stamp
        t.header.frame_id = self.base_frame
        prefix = self.ns[1:] + "_" if len(self.ns) > 1 else ""
        t.child_frame_id = f"{prefix}vr_target_pose"
        t.transform.translation.x = float(translation[0])
        t.transform.translation.y = float(translation[1])
        t.transform.translation.z = float(translation[2])
        t.transform.rotation.x = float(rotation[0])
        t.transform.rotation.y = float(rotation[1])
        t.transform.rotation.z = float(rotation[2])
        t.transform.rotation.w = float(rotation[3])
        self.tf_broadcaster.sendTransform(t)

        # Publish Gripper
        if self.gripper_type == 'franka_default' and self.gripper:
            if not self._gripper_opened and self.gripper.is_ready():
                    self.gripper.open() # Forces it to 1.0 (Open)
                    self._gripper_opened = True
                    return msg
            elif self.gripper.is_ready():
                # VR trigger convention: ~1.0 pressed, ~0.0 released
                is_currently_pressed = target_gripper > 0.6
                
                if is_currently_pressed and not self._trigger_pressed_last_tick:
                    # TOGGLE the state
                    self.last_gripper_state = not self.last_gripper_state
                    
                    if self.last_gripper_state: # New state is CLOSED
                        self.gripper.close()
                        print(f'FRANKA [{self.ns}] | TOGGLE: CLOSING (Trigger: {target_gripper:.3f})')
                    else: # New state is OPEN
                        self.gripper.open()
                        print(f'FRANKA [{self.ns}] | TOGGLE: OPENING (Trigger: {target_gripper:.3f})')

                # Update the tracker for the next tick
                self._trigger_pressed_last_tick = is_currently_pressed
        else:
            # Default Trajectory Publisher (Robotis)
            gripper_msg = JointTrajectory()
            gripper_msg.header.stamp = self.get_clock().now().to_msg()
            
            prefix = self.ns[1:] + "_" if self.ns != "" else ""
            gripper_msg.joint_names = [f"{prefix}rh_r1"]
            
            point = JointTrajectoryPoint()
            point.positions = [float(target_gripper * 1.1)]
            
            # ~66ms duration for trajectory execution to match 15Hz loop
            point.time_from_start.nanosec = 20_000_000 # 66_666_666
            gripper_msg.points = [point]
            self.gripper_publisher_.publish(gripper_msg)
        return msg

    def _publish_debug_info(self, msg_header, controller_info, controller_action_info, final_translation, final_rotation):
        """Publish massive debugging message for data collection"""
        debug_msg = FMQDebug()
        debug_msg.header = msg_header
        debug_msg.movement_enabled = controller_info["movement_enabled"]

        debug_msg.vr_raw_pose.position =  self.to_ros_point(controller_action_info["vr_raw_pos"])
        debug_msg.vr_raw_pose.orientation = self.to_ros_quat(controller_action_info["vr_raw_quat"])

        debug_msg.vr_origin.position =  self.to_ros_point(controller_action_info["vr_origin_pos"])
        debug_msg.vr_origin.orientation = self.to_ros_quat(controller_action_info["vr_origin_quat"])

        debug_msg.vr_pose.position =  self.to_ros_point(controller_action_info["vr_pos"])
        debug_msg.vr_pose.orientation = self.to_ros_quat(controller_action_info["vr_quat"])

        debug_msg.robot_raw_pose.position =  self.to_ros_point(controller_action_info["robot_raw_pos"])
        debug_msg.robot_raw_pose.orientation = self.to_ros_quat(controller_action_info["robot_raw_quat"])

        debug_msg.robot_origin.position =  self.to_ros_point(controller_action_info["robot_origin_pos"])
        debug_msg.robot_origin.orientation = self.to_ros_quat(controller_action_info["robot_origin_quat"])

        debug_msg.robot_pose.position =  self.to_ros_point(controller_action_info["robot_pos"])
        debug_msg.robot_pose.orientation = self.to_ros_quat(controller_action_info["robot_quat"])

        debug_msg.robot_target_pose.position =  self.to_ros_point(controller_action_info["robot_target_pos"])
        debug_msg.robot_target_pose.orientation = self.to_ros_quat(controller_action_info["robot_target_quat"])
        
        if self.controller.last_target is not None:
            # 1. Position Delta
            delta_pos = final_translation - self.controller.last_target["pos"]
            
            # 2. Quaternion Delta (Relative Rotation)
            r_prev = Rotation.from_quat(self.controller.last_target["quat"])
            r_curr = Rotation.from_quat(final_rotation)
            
            # r_curr * r_prev.inv() gives the rotation needed to get from prev to curr
            r_diff = r_curr * r_prev.inv() 
            delta_quat = r_diff.as_quat()
            if delta_quat[3] < 0.0:
                delta_quat = -delta_quat
        else:
            delta_pos = np.zeros(3)
            delta_quat = np.array([0.0, 0.0, 0.0, 1.0])

        debug_msg.delta_target_pose.position = self.to_ros_point(delta_pos)
        debug_msg.delta_target_pose.orientation = self.to_ros_quat(delta_quat)
        
        self.debug_publisher_.publish(debug_msg)

    def timer_callback(self):
        # Ensure robot client is ready before processing
        if not self.robot.is_ready():
            if self._uses_joint_home():
                self._joint_home_tick(False)   # a joint homing must not outlive the B check
            return

        controller_info = self.controller.get_info()
        a_pressed, b_pressed = self._handle_recording_triggers(controller_info)

        succ, robot_state_dict = self._get_current_robot_state()
        if not succ:
            if self._uses_joint_home():
                self._joint_home_tick(False)
            return

        # 1. ALWAYS override with C++ feedback before calculating VR math
        if self.latest_cmd_pos is not None and controller_info["movement_enabled"]:
            robot_state_dict["cartesian_position"] = self.latest_cmd_pos.copy()
            robot_state_dict["cartesian_rotation"] = self.latest_cmd_quat.copy()

        # 2. Synchronous Poll (Calculates everything once)
        result = self.controller.poll_and_process(robot_state_dict)

        # B with home_joints: a joint homing while B is held on a tracked controller (a lost one
        # counts as released). Without home_joints, B below drives to the Cartesian home_pose.
        if self._uses_joint_home():
            tracked = result is not None and result[2] != {}
            if self._joint_home_tick(b_pressed and tracked):
                return

        if result is None or result[2] == {}:
            return
        
        target_pose, target_gripper, controller_action_info = result

        # 3. Handle initialization/sync
        if self.controller.last_target is None:
            self.controller.last_target = {
                "pos": robot_state_dict["cartesian_position"].copy(), 
                "quat": robot_state_dict["cartesian_rotation"].copy()
            }

        # 4. Gating (Idle State)
        if not controller_info["movement_enabled"] and not b_pressed:
            self.last_raw_target = None

            # Re-anchor on every idle tick, not only on release: anything else may move the arm
            # while teleop is idle, and the next grip press anchors the VR mapping on last_target
            # (oculus_controller.reset_origin) - a stale one drives the arm back to where teleop
            # left it. Anchor on the measured pose, not the commanded one: cmd_pose sits ~30 mm
            # (right) / ~56 mm (left) above actual_pose in z to hold the arm against gravity, so
            # anchoring there re-published that offset as a new target and the EE climbed by the
            # sag amount on every tap of the teleop button.
            sync_pos = self.latest_actual_pos.copy() if self.latest_actual_pos is not None \
               else robot_state_dict["cartesian_position"].copy()
            sync_quat = self.latest_actual_quat.copy() if self.latest_actual_quat is not None \
                         else robot_state_dict["cartesian_rotation"].copy()
            self.controller.last_target = {"pos": sync_pos, "quat": sync_quat}
            self.controller.robot_origin = {"pos": sync_pos, "quat": sync_quat}
            if hasattr(self.controller, 'vr_state') and self.controller.vr_state is not None:
                self.controller.vr_origin = {
                    "pos": self.controller.vr_state["pos"].copy(),
                    "quat": self.controller.vr_state["quat"].copy()
                }

            idle_pos = self.controller.last_target["pos"]
            idle_quat = self.controller.last_target["quat"]

            # Broadcast idle state to data collector natively at 15Hz
            debug_msg = FMQDebug()
            debug_msg.header.stamp = self.get_clock().now().to_msg()
            debug_msg.header.frame_id = self.base_frame
            debug_msg.movement_enabled = False
            self.debug_publisher_.publish(debug_msg)

            # Broadcast Target TF while idle (follows robot)
            t = TransformStamped()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id = self.base_frame
            prefix = self.ns[1:] + "_" if len(self.ns) > 1 else ""
            t.child_frame_id = f"{prefix}vr_target_pose"
            t.transform.translation.x = float(idle_pos[0])
            t.transform.translation.y = float(idle_pos[1])
            t.transform.translation.z = float(idle_pos[2])
            t.transform.rotation.x = float(idle_quat[0])
            t.transform.rotation.y = float(idle_quat[1])
            t.transform.rotation.z = float(idle_quat[2])
            t.transform.rotation.w = float(idle_quat[3])
            self.tf_broadcaster.sendTransform(t)
            
            return
        
        # Pull standard action intent from VR Controller
        # target_pose, target_gripper, controller_action_info = self.controller.forward(robot_state_dict)

        if not controller_action_info: # empty dict implies no poses from meta quest Yet
            self.get_logger().debug("VR Poses unavailable, skipping loop.")
            return

        if b_pressed:
            home = self._compute_home_override(b_pressed)
            if home is None:
                self.get_logger().warn('B: no home_pose configured for this arm.', throttle_duration_sec=5.0)
                return
            translation, rotation = home
        else:
            # Standard VR Teleop
            target_pos_vr = target_pose[:3]
            target_quat_vr = target_pose[3:]

            translation, rotation = self._apply_safety_shields(
                target_pos_vr, 
                target_quat_vr, 
                controller_action_info
            )
            
        # 5. Execute and Log
        pose_msg = self._publish_commands(translation, rotation, target_gripper)
        self._publish_debug_info(pose_msg.header, controller_info, controller_action_info, translation, rotation)
        self.controller.last_target = {"pos": translation.copy(), "quat": rotation.copy()}


def main(args=None):
    rclpy.init(args=args)
    node = CartesianPosePublisher()

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):   # SIGINT / SIGTERM (ros2 launch, studio)
        pass
    finally:
        node.controller.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
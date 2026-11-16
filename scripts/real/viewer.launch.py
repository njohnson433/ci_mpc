"""Live viewer for the C3+ push runners (2026-11-16): RViz2 with the planner / perception / robot topics.

  ros2 launch scripts/real/viewer.launch.py                 # RViz2 (scripts/real/viewer.rviz)
  ros2 launch scripts/real/viewer.launch.py foxglove:=true  # + foxglove_bridge on ws://<host>:8765 (Foxglove app)
  ros2 launch scripts/real/viewer.launch.py rviz:=false foxglove:=true

Use the same ROS_DOMAIN_ID as the runner. The robot model comes from its own robot_state_publisher under the
"viz/" TF prefix (fr3_spacer3.urdf, /joint_states) + an identity base -> viz/base, so it never fights the bring-up's
TF and also works against fake_push_robot.py, which publishes no TF.
Topics drawn: /c3plus/viz/plan, /c3plus/viz/state (scripts/real/c3_viz.py), /perception/viz,
/perception/viz/points_<cam> (ci_mpc_perception/viz.py), /zed/color/image_raw (runner --arrow / ZED_RGB only).
RViz runs at nice 10. On a real-robot run it is one more process on the control PC (RViz ~1 core + GPU): if the
robot shows communication_constraints_violation, run the viewer on a second PC on the same network / domain.
"""
import os
import re

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))


def _robot(context):
    urdf = os.path.expanduser(LaunchConfiguration("urdf").perform(context))
    with open(urdf) as fh:
        txt = fh.read()
    # absolute mesh paths -> file:// (RViz's resource retriever does not resolve bare paths)
    txt = re.sub(r'filename="(/[^"]+)"', r'filename="file://\1"', txt)
    return [
        Node(package="robot_state_publisher", executable="robot_state_publisher", name="viz_robot_state_publisher",
             parameters=[{"robot_description": txt, "frame_prefix": "viz/"}],
             remappings=[("/robot_description", "/viz/robot_description")], output="log"),
        Node(package="tf2_ros", executable="static_transform_publisher", name="viz_base_tf",
             arguments=["--frame-id", "base", "--child-frame-id", "viz/base"], output="log"),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("foxglove", default_value="false"),
        DeclareLaunchArgument("urdf", default_value="~/ci_mpc_assets/fr3_spacer3.urdf"),
        DeclareLaunchArgument("config", default_value=os.path.join(HERE, "viewer.rviz")),
        OpaqueFunction(function=_robot),
        Node(package="rviz2", executable="rviz2", name="c3plus_viewer", arguments=["-d", LaunchConfiguration("config")],
             prefix="nice -n 10", condition=IfCondition(LaunchConfiguration("rviz")), output="log"),
        Node(package="foxglove_bridge", executable="foxglove_bridge", name="foxglove_bridge",
             parameters=[{"port": 8765, "topic_whitelist": ["/c3plus/.*", "/perception/.*", "/joint_states", "/tf",
                                                             "/tf_static", "/viz/robot_description", "/zed/color/.*"]}],
             condition=IfCondition(LaunchConfiguration("foxglove")), output="log"),
    ])

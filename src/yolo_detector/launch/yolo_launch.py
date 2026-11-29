from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        # Node 1: Camera (synthetic checkerboard or webcam)
        Node(
            package='image_tools',
            executable='cam2image',
            name='camera',
            remappings=[
                ('/image', '/camera/image_raw')
            ],
            output='screen'
        ),
        
        # Node 2: YOLO Detector
        Node(
            package='yolo_detector',
            executable='yolo_node',
            name='yolo_detector',
            output='screen'
        ),
        
        # Node 3: Image Viewer (optional - comment out if you don't want the GUI)
        Node(
            package='image_tools',
            executable='showimage',
            name='image_viewer',
            remappings=[
                ('/image', '/camera/image_detected')
            ],
            output='screen'
        )
    ])
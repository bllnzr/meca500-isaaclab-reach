# Robot asset

The Meca500 R3 USD is not part of this repository.

1. Import the Meca500 R3 URDF from Mecademic's ROS description package with Isaac Sim's
   URDF importer (*File → Import*). Use a fixed base and position-controlled joints.
2. Save it as `assets/meca500.usd` together with any files it references, or set
   `MECA500_USD_PATH=/path/to/meca500.usd`.

The training runs used a single stage named `meca_500_r3` with six revolute joints.
The robot's terminal link (after joint 6) is the last rigid body of the articulation.
The environment uses that body as the end effector.

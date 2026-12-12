# 3D model for the report page

Builds `report/media/robot.glb`, used by the report page's 3D views (`report/robot.js` loads and
poses it; `robot-view.js` is the view under Hardware, `run.js` the step-by-step run).

Inputs (not in the repo):
- `Robotic Arm Schematics.3dm`: Hiwonder's LeArm AI model, in the "3. Technical Parameters &
  Diagram" folder of their LeArm resources Google Drive (linked from the LeArm AI docs appendix).
  The file has two copies of the arm; the one with the K210 camera is used.
- Our rail parts as STL (`Hori_Conn`, `Endstop`, `Base_Plate`, `Bot_Spacer`, `Ultrasonic Mount`).

```
pip install rhino3dm trimesh numpy fast-simplification DracoPy
python extract_arm.py "Robotic Arm Schematics.3dm" arm.pkl
python build_glb.py arm.pkl path/to/stl raw.glb
python draco_glb.py raw.glb ../../report/media/robot.glb
```

`draco_glb.py` compresses the meshes (about 12 MB to 1 MB); the page decodes them with three.js's
DRACOLoader. The rail parts are placed by hand from photos and `config/rail.yaml` / `fetch.yaml`: the
crossbar at desk y 0.441, supports at the quarter points, end plates at both ends.

`arm_links.py` splits the arm into links by where each part sits relative to the joint axes
(found from the servo horns in Hiwonder's model). Each moving part is a node at its joint:
`carriage`, `yaw`, `shoulder`, `elbow`, `wrist`, `roll`, and the gripper linkage (`gear_L/R`,
`idler_L/R`, `finger_L/R`); `tip` marks the fingertips. The page reads the link lengths and rest
angles from these node positions, so the model and the inverse kinematics stay in step.

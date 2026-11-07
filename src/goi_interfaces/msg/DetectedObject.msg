# One object seen by the overhead camera, in the desk frame (see goi_bringup/config/rail.yaml).
string label
float32 confidence
geometry_msgs/Point position    # m; z is the assumed object height (one camera can't measure it)
float32[4] box_px               # x1 y1 x2 y2 in the camera image

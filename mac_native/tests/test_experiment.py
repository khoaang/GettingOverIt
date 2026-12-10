import csv
import json
from pathlib import Path

import numpy as np
import pytest

from goi_mac import cli
from goi_mac.calibration import teach_rail
from goi_mac.config import load_config
from goi_mac.experiment import RunLog, run_trials
from goi_mac.vision import Measurement


@pytest.fixture
def cfg():
    return load_config(Path(__file__).parents[1]/"config.example.json")


def environment(s=.2, fail_after=False):
    q = cli.example_pose()
    class Arm:
        stopped=False
        calls=0
        def execute_plan(self, plan, _):
            assert not self.stopped
            self.calls+=1
            self.s+=.8*plan.delta_m
        def stop(self): self.stopped=True
    arm=Arm()
    arm.s=s
    class Observer:
        def measure(self):
            if fail_after and arm.calls:
                raise ValueError("Fixed reference tag not visible")
            T=np.eye(4)
            T[1,3]=arm.s
            return Measurement(T,q,np.zeros((24,24,3),np.uint8),{"synthetic": True})
    rail={"origin_W_m":[0,0,0],"direction_W":[0,1,0],"R_W_B":np.eye(3).tolist(),
          "s_min_m":0,"s_max_m":.5,"max_cross_track_m":.01,"max_rotation_deg":5}
    return arm,Observer(),rail,q


def test_trials_log_actual_feedback_not_requested_distance(tmp_path,cfg):
    arm,obs,rail,q=environment()
    log=RunLog(tmp_path/"run",cfg,"simulation")
    try:
        run_trials(arm,obs,q,rail,cfg,[.01,-.01],log)
    finally: log.close()
    rows=list(csv.DictReader((tmp_path/"run/trials.csv").open()))
    assert [r["status"] for r in rows]==["ok","ok"]
    assert [float(r["displacement_mm"]) for r in rows]==pytest.approx([8,-8])
    assert (tmp_path/"run/001-before.jpg").exists()
    assert (tmp_path/"run/002-after.json").exists()


def test_lost_tag_aborts_queue_and_leaves_missing_value_blank(tmp_path,cfg):
    arm,obs,rail,q=environment(fail_after=True)
    log=RunLog(tmp_path/"run",cfg,"simulation")
    try:
        with pytest.raises(ValueError,match="not visible"):
            run_trials(arm,obs,q,rail,cfg,[.01,.01],log)
    finally: log.close()
    row=list(csv.DictReader((tmp_path/"run/trials.csv").open()))[0]
    assert row["status"]=="failed" and row["displacement_mm"]==""
    assert arm.calls==1 and arm.stopped


def test_rail_end_limit_blocks_motion(tmp_path,cfg):
    arm,obs,rail,q=environment(s=.475)
    log=RunLog(tmp_path/"run",cfg,"simulation")
    try:
        with pytest.raises(ValueError,match="limits"):
            run_trials(arm,obs,q,rail,cfg,[.02],log)
    finally: log.close()
    assert arm.calls==0 and arm.stopped


def test_keyboard_interrupt_is_recorded_and_stops_queue(tmp_path,cfg):
    arm,obs,rail,q=environment()
    def interrupt(*_): raise KeyboardInterrupt()
    arm.execute_plan=interrupt
    log=RunLog(tmp_path/"run",cfg,"simulation")
    try:
        with pytest.raises(KeyboardInterrupt):
            run_trials(arm,obs,q,rail,cfg,[.01],log)
    finally: log.close()
    row=list(csv.DictReader((tmp_path/"run/trials.csv").open()))[0]
    assert row["status"]=="interrupted" and arm.stopped


def test_rail_teaching_uses_camera_frame_and_calibration_identity():
    first={"T_W_B":np.eye(4).tolist(),"calibration_id":"same"}
    B=np.eye(4); B[0,3]=.4
    second={"T_W_B":B.tolist(),"calibration_id":"same"}
    rail=teach_rail(first,second,.02,.4)
    assert rail["direction_W"]==[1,0,0]
    assert rail["s_max_m"]==pytest.approx(.4)
    with pytest.raises(ValueError,match="ruler"):
        teach_rail(first,second,.02,.35)
    second["calibration_id"]="changed"
    with pytest.raises(ValueError,match="same"):
        teach_rail(first,second,.02)


def test_cli_demo_and_plan_never_open_hardware(monkeypatch,tmp_path):
    def forbidden(*_,**__): raise AssertionError("Hardware must stay closed")
    monkeypatch.setattr(cli,"ArmSerial",forbidden)
    monkeypatch.setattr(cli,"Camera",forbidden)
    cfg=str(Path(__file__).parents[1]/"config.example.json")
    assert cli.main(["--config",cfg,"plan","--mm","10"])==0
    assert cli.main(["--config",cfg,"demo","--out",str(tmp_path/"demo")])==0


def test_unconfigured_live_run_fails_without_opening_serial(monkeypatch,tmp_path):
    def forbidden(*_,**__): raise AssertionError("Hardware must stay closed")
    monkeypatch.setattr(cli,"ArmSerial",forbidden)
    monkeypatch.setattr(cli,"Camera",forbidden)
    cfg=str(Path(__file__).parents[1]/"config.example.json")
    assert cli.main(["--config",cfg,"run","--strokes-mm","10","--execute","--out",str(tmp_path/"run")])==1
    assert not (tmp_path/"run").exists()


def test_nan_settings_rejected(tmp_path,cfg):
    cfg["motion"]["desk_z_m"]=float("nan")
    path=tmp_path/"bad.json"; path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match="Nonfinite"):
        load_config(path)


def test_configured_run_preflight_never_opens_hardware(monkeypatch,tmp_path,cfg):
    from goi_mac.config import write_json
    from goi_mac.experiment import fingerprint
    from goi_mac.upstream import kin
    def forbidden(*_,**__): raise AssertionError("Hardware must stay closed")
    monkeypatch.setattr(cli,"ArmSerial",forbidden)
    monkeypatch.setattr(cli,"Camera",forbidden)
    intrinsics={"K":[[600,0,320],[0,600,240],[0,0,1]],"dist":[0]*5,"image_size":[640,480]}
    handeye={"T_E_C":np.eye(4).tolist(),"mount":cfg["camera_mount"],"roll_sign":cfg["roll_sign"],
             "tag":cfg["tag"],"intrinsics":intrinsics,"directions":cfg["serial"]["directions"],
             "links_m":[kin.LINK_1,kin.LINK_2,kin.LINK_3,kin.LINK_4]}
    for key,data in (("intrinsics",intrinsics),("handeye",handeye),("observation",{"q":cli.example_pose()})):
        path=tmp_path/f"{key}.json"
        write_json(path,data); cfg[f"{key}_file"]=str(path)
    _,_,rail,_=environment()
    rail["calibration_id"]=fingerprint(cli.calibration_bundle(cfg))
    write_json(tmp_path/"rail.json",rail); cfg["rail_file"]=str(tmp_path/"rail.json")
    write_json(tmp_path/"config.json",cfg)
    assert cli.main(["--config",str(tmp_path/"config.json"),"run","--strokes-mm=10,-10,20,-20"])==0
    # Changing calibration must invalidate previously taught rail coordinates.
    handeye["T_E_C"][0][3]=.01
    write_json(tmp_path/"handeye.json",handeye)
    assert cli.main(["--config",str(tmp_path/"config.json"),"run","--strokes-mm=10"])==1

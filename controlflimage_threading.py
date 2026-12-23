# -*- coding: utf-8 -*-
"""
Created on Wed Dec 28 14:17:04 2022

@author: yasudalab
"""
print("controlflimage_threading.py is imported")

import os
import glob
import math
import subprocess
from time import monotonic, sleep
from datetime import datetime
import numpy as np
import cv2
import configparser
import threading
import pyautogui
import psutil
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from skimage.measure import label, regionprops
from tkinter_textinfowindow import TextWindow
from utility.send_notification import read_slack_webhook_url, send_slack_notification
from FLIMageAlignment import flim_files_to_nparray,Align_4d_array,Align_3d_array,get_xyz_pixel_um,single_plane_align_with3dstack_flimfile, get_flimfile_list
from FLIM_pipeClient import FLIM_Com,FLIM_message_received
from flim_header_check import grab_matches_reference
from find_close_remotecontrol import close_remote_control, window_exists_startswith
from find_yes_overwrite_warning import close_overwrite_warning
from find_motor_connection_error import close_motor_connection_error
from multidim_tiff_viewer import threeD_array_click, read_xyz_single


SLACK_WEBHOOK_TXT_PATH = r"C:\Users\yasudalab\Documents\Tetsuya_GIT\controlFLIMage\utility\slack_webhook_url.txt"

def long_axis_detection(props,HalfLen_c=0.35):
    y0, x0 = props.centroid
    orientation = props.orientation
    x1 = x0 + math.cos(orientation) * HalfLen_c * props.minor_axis_length
    y1 = y0 - math.sin(orientation) * HalfLen_c * props.minor_axis_length
    x2 = x0 - math.sin(orientation) * HalfLen_c * props.major_axis_length
    y2 = y0 - math.cos(orientation) * HalfLen_c * props.major_axis_length
    x1_1 = x0 - math.cos(orientation) * HalfLen_c * props.minor_axis_length
    y1_1 = y0 + math.sin(orientation) * HalfLen_c * props.minor_axis_length
    x2_1 = x0 + math.sin(orientation) * HalfLen_c * props.major_axis_length
    y2_1 = y0 + math.cos(orientation) * HalfLen_c * props.major_axis_length
    return x0,x1,x2,x1_1,x2_1,y0,y1,y2,y1_1,y2_1

def perpendicular_intersection(spine_x, spine_y, 
                               dend_slope, dend_intercept):
    """Foot of perpendicular from spine onto dendrite line y = m*x + b.

    Handles near-horizontal dendrites (dend_slope ~ 0), where the perpendicular
    is vertical and x_intersection == spine_x.
    """
    if abs(float(dend_slope)) < 1e-12:
        x_intersection = float(spine_x)
        y_intersection = float(dend_slope) * x_intersection + float(dend_intercept)
        return x_intersection, y_intersection

    perpendicular_slope = -1.0 / float(dend_slope)
    perpendicular_intercept = float(spine_y) - perpendicular_slope * float(spine_x)

    x_intersection = (
        (perpendicular_intercept - float(dend_intercept))
        / (float(dend_slope) - perpendicular_slope)
    )
    y_intersection = float(dend_slope) * x_intersection + float(dend_intercept)
    return x_intersection, y_intersection

def plot_uncaging_point(props, binary, blur, image, candi_y,
                        candi_x, cuboid_ZYX,just_plot=True):
    vmax=blur.max()
    kwargs_ex = {'cmap':'gray',
                 'vmin':0,
                 'vmax':vmax,
                 'interpolation':'none'}
    kwargs_bin = {'cmap':'gray',
                 'vmin':0,
                 'vmax':1,
                 'interpolation':'none'}
    kwargs_uncag = dict(c="y",marker="+",s=200)

    plt.figure()
    f, axarr = plt.subplots(1,3)
    x0,x1,x2,x1_1,x2_1,y0,y1,y2,y1_1,y2_1 = long_axis_detection(props
                                                                )
    axarr[2].imshow(binary,**kwargs_bin) #Make sure that vmin is less than 1.
    axarr[2].plot((x1_1, x1), (y1_1, y1), '-c', linewidth=2.5)
    axarr[2].plot((x2_1, x2), (y2_1, y2), '-c', linewidth=2.5)
    axarr[2].plot(x0, y0, '.g', markersize=15)
    axarr[2].plot([cuboid_ZYX[2],candi_x],[cuboid_ZYX[1],candi_y],
                  c="m",marker=".",lw=1)
    axarr[2].scatter(cuboid_ZYX[2],cuboid_ZYX[1],c="r",marker="*")
    axarr[2].scatter(candi_x,candi_y,**kwargs_uncag)
    axarr[1].imshow(blur,**kwargs_ex)
    axarr[1].scatter(candi_x,candi_y,**kwargs_uncag)

    axarr[0].imshow(image,**kwargs_ex);
    axarr[0].scatter(candi_x,candi_y,**kwargs_uncag)
    for j in range(3):
        axarr[j].axis('off')
    if just_plot==True:
        plt.show()
        return
    else:
        return f, axarr


def plot_uncaging_point_dend_slope(vector_yx, 
                                   binary, blur, image,
                                   candi_y, candi_x, 
                                   cuboid_ZYX,just_plot=True):
    vmax=blur.max()
    kwargs_ex = {'cmap':'gray',
                 'vmin':0,
                 'vmax':vmax,
                 'interpolation':'none'}
    kwargs_bin = {'cmap':'gray',
                 'vmin':0,
                 'vmax':1,
                 'interpolation':'none'}
    kwargs_uncag = dict(c="y",marker="+",s=200)

    plt.figure()
    f, axarr = plt.subplots(1,3)

    axarr[2].imshow(binary,**kwargs_bin) #Make sure that vmin is less than 1.
    axarr[2].arrow(cuboid_ZYX[2],cuboid_ZYX[1],
                    vector_yx[1], vector_yx[0], 
                    color = 'g')
    axarr[2].arrow(cuboid_ZYX[2], cuboid_ZYX[1],
                    -vector_yx[1], -vector_yx[0], 
                    color = 'g')
    
    axarr[2].scatter(candi_x,candi_y,**kwargs_uncag)
    
    axarr[1].imshow(blur,**kwargs_ex)
    axarr[1].scatter(candi_x,candi_y,**kwargs_uncag)

    axarr[0].imshow(image,**kwargs_ex);
    axarr[0].scatter(candi_x,candi_y,**kwargs_uncag)
    
    for j in range(3):
        axarr[j].axis('off')
    if just_plot==True:
        print("plot show")
        plt.show()
        return
    else:
        return f, axarr

def plot_uncaging_point_dend_slope_with_original(
                                   vector_yx, 
                                   original,
                                   binary, blur, image,
                                   candi_y, candi_x, 
                                   cuboid_ZYX,just_plot=True,
                                   ):
    vmax=blur.max()
    kwargs_ex = {'cmap':'gray',
                 'vmin':0,
                 'vmax':vmax,
                 'interpolation':'none'}
    
    kwargs_bin = {'cmap':'gray',
                 'vmin':0,
                 'vmax':1,
                 'interpolation':'none'}
    kwargs_uncag = dict(c="y",marker="+",s=200)

    plt.figure()
    f, axarr = plt.subplots(1,4)

    axarr[3].imshow(binary,**kwargs_bin) #Make sure that vmin is less than 1.
    axarr[3].arrow(cuboid_ZYX[2],cuboid_ZYX[1],
                    vector_yx[1], vector_yx[0], 
                    color = 'g')
    axarr[3].arrow(cuboid_ZYX[2], cuboid_ZYX[1],
                    -vector_yx[1], -vector_yx[0], 
                    color = 'g')
    
    axarr[3].scatter(candi_x,candi_y,**kwargs_uncag)
    
    axarr[2].imshow(blur,**kwargs_ex)
    axarr[2].scatter(candi_x,candi_y,**kwargs_uncag)

    axarr[1].imshow(image,**kwargs_ex);
    axarr[1].scatter(candi_x,candi_y,**kwargs_uncag)

    axarr[0].imshow(original,**kwargs_ex);
    axarr[0].scatter(candi_x,candi_y,**kwargs_uncag)
    
    for j in range(4):
        axarr[j].axis('off')
    if just_plot==True:
        print("plot show")
        plt.show()
        return
    else:
        return f, axarr


def sleep_countdown(total_sec: int):
    for i in range(total_sec):
        print(total_sec - i,  end = " ")
        #Below makes thre responce to Ctrl + C quicker
        for j in range(10):
            sleep(0.1) 

class Timecounter():
    def __init__(self):
        pass
    def tick(self):
        self.start = datetime.now()
    def tock(self, return_int = True):
        end = datetime.now()
        diff = end - self.start
        if return_int:
            return int(diff.total_seconds())
        else:
            return diff

def kill_process(target_name = "FLIMage.exe"):
    for proc in psutil.process_iter(["pid", "name"]):
        name = proc.info["name"]
        if name and name.lower() == target_name.lower():
            try:
                # Try graceful termination first
                proc.terminate()
                proc.wait(timeout=3)
                print(f"Gracefully terminated {name}")
            except psutil.TimeoutExpired:
                # Force kill if process does not exit
                proc.kill()
                print(f"Forcibly terminated {name}")
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                print(f"Could not terminate {name}")
                pass
    print("Done")


# A normal highmag grab in this rig finishes in about 30 s. A lowmag stack
# occasionally runs longer than 120 s. The wait used to be capped by interval_sec
# (often 50 s) and, when that loop ended, still returned success while FLIMage
# was grabbing. The limit below is independent of interval_sec.
GRAB_TIMEOUT_CAP_SEC = 300.0
GRAB_QUERY_ERROR_LIMIT = 5


def grab_wait_lead_sec(expected_grab_duration_sec: float) -> float:
    """Seconds to sleep before the first IsGrabbing poll.

    The old lead slept the whole expected duration first. A grab that finished
    earlier then sat idle until that sleep ended, which is the pause after the
    image is already done. Poll immediately instead.

    Args:
        expected_grab_duration_sec: hint only. Not a delay.

    Returns:
        Always 0.
    """
    del expected_grab_duration_sec
    return 0.0


def resolve_grab_timeout_sec(expected_grab_duration_sec: float) -> float:
    """Wall-clock limit for one grab.

    300 s. A short expected duration does not lower this: a lowmag stack can
    outlast that hint. FLIMAGE_GRAB_TIMEOUT_SEC replaces this for tests.
    An explicit max_waiting_sec on the wait call still wins over this value.

    Args:
        expected_grab_duration_sec: hint passed to set_param. Not the limit.

    Returns:
        Timeout in seconds.
    """
    del expected_grab_duration_sec
    override = os.environ.get("FLIMAGE_GRAB_TIMEOUT_SEC")
    if override:
        return float(override)
    return GRAB_TIMEOUT_CAP_SEC


def poll_until_grab_stops(
    is_grabbing,
    *,
    timeout_sec: float,
    sleep_every_sec: float,
    clock,
    sleep_fn,
    on_timeout,
    max_query_errors: int = GRAB_QUERY_ERROR_LIMIT,
) -> tuple[bool, str]:
    """Poll until the grab stops or timeout_sec is crossed.

    Args:
        is_grabbing: returns 0 when FLIMage is not grabbing. May raise.
        timeout_sec: wall time from clock() == 0. Not an iteration count.
        sleep_every_sec: pause between polls.
        clock: seconds since the wait started.
        sleep_fn: called with sleep_every_sec between polls.
        on_timeout: called with elapsed seconds when the limit is crossed
            while the grab is still running.
        max_query_errors: failed IsGrabbing queries before giving up.

    Returns:
        (True, "done") when a poll reports not grabbing.
        (False, "timeout") after on_timeout.
        (False, "query_failed") when IsGrabbing fails too many times.
    """
    errors = 0
    while True:
        elapsed = float(clock())
        if elapsed > float(timeout_sec):
            on_timeout(elapsed)
            return False, "timeout"
        try:
            grabbing = int(is_grabbing())
        except Exception:
            errors += 1
            if errors > max_query_errors:
                return False, "query_failed"
            sleep_fn(sleep_every_sec)
            continue
        if grabbing == 0:
            return True, "done"
        sleep_fn(sleep_every_sec)


def release_stuck_grab(
    send_stop,
    is_grabbing,
    *,
    sleep_fn,
    clock,
    stop_wait_sec: float,
    kill,
    screenshot,
) -> str:
    """Send StopGrab, then kill FLIMage if it is still grabbing.

    Args:
        send_stop: sends StopGrab.
        is_grabbing: returns 0 when the grab has ended. May raise.
        sleep_fn: pause while waiting for StopGrab.
        clock: seconds, increasing.
        stop_wait_sec: how long to wait after StopGrab before killing.
        kill: terminates FLIMage.
        screenshot: captures the screen before the kill.

    Returns:
        "stopped" when IsGrabbing clears, otherwise "killed".
    """
    send_stop()
    deadline = float(clock()) + float(stop_wait_sec)
    while float(clock()) < deadline:
        try:
            if int(is_grabbing()) == 0:
                return "stopped"
        except Exception:
            break
        remaining = deadline - float(clock())
        if remaining <= 0:
            break
        sleep_fn(min(0.5, remaining))
    screenshot()
    kill()
    return "killed"


def wait_until_path_exists(
    path: str,
    *,
    timeout_sec: float,
    clock,
    sleep_fn,
    exists,
) -> bool:
    """True when exists(path) within timeout_sec of clock() == 0."""
    while True:
        if exists(path):
            return True
        if float(clock()) > float(timeout_sec):
            return False
        sleep_fn(0.2)


def z_after_stack_should_return(z_before, z_after, tol_um=1.5):
    """Z to command when a finished stack is still far from its pre-grab Z.

    Returns None when the stage is already within ``tol_um`` (or a value is missing).
    A leftover ASI TTL step is several micrometers in one direction. Real sample
    drift is left for the image alignment that runs after this check.
    """
    if z_before is None or z_after is None:
        return None
    if abs(float(z_after) - float(z_before)) <= float(tol_um):
        return None
    return float(z_before)


class Control_flimage():

    def __init__(self,ini_path=r'DirectionSetting.ini',
                debug_mode = False):
        print("START")
        self.error_dict = {}
        self.max_error_num = 20
        self.XYsize_ini_path = r"XYsize.ini"
        self.flimage_exe = r"C:\Users\yasudalab\Documents\Tetsuya_GIT\FLIMage2\bin\Debug\FLIMage.exe"
        self.error_log_path = os.path.join(os.path.dirname(ini_path), "error_log.log")
        self.debug_log_path = os.path.join(os.path.dirname(ini_path), "debug_log.log")
        self.debug_mode = debug_mode
        self.print_responses = debug_mode
        self.check_pulse_rate = True
        self.flim = FLIM_Com(debug_log_mode=self.debug_mode, debug_log_path=self.debug_log_path)
        self.first_connect_check()
        self.flim.print_responses = self.print_responses

        if self.flim.Connected:
            print("Good Connection")
            self.flim.messageReceived += FLIM_message_received #Add your function to  handle.
            self.flim.sendCommand('SetOverwriteWarningOff')
        else:
            self.reconnect()
        
        if self.debug_mode:
            self.print_responses = True
            with open(self.debug_log_path, "a") as f:
                f.write(f"{datetime.now()}, Debug mode is on\n")
                version = self.get_val_sendCommand("State.Acq.version")
                f.write(f"FLIMage version: {version}\n")


        self.example_image()
        self.cuboid_ZYX=[1,20,20]
        self.default_cuboid_ZYX=[1,20,20]
        self.uncaging_x=0
        self.uncaging_y=0
        self.SpineHeadToUncaging_um=0.2
        self.uncaging_relativeZ_moved = 0
        self.Spine_ZYX=False
        self.NthAc=0
        self.Num_zyx_drift = {}
        self.showWindow = False
        self.syncrate = 0
        self.bool_show_drift_after_align = False
        self.x_um = 0 #For detecting not assigned value
        self.RepeatNum=1
        self.interval_sec=120
        self.ch=0
        self.expected_grab_duration_sec = 2
        self.wait_before_sending_unc_pos_sec = 2
        # Check each grab's header layout against the first file before aligning.
        self.check_grab_layout = True
        self.last_grab_layout_error = ""
        # Optional callable(flim_path) -> bool, False when the grab has no photon
        # signal (PMT dropout; see ongoing/ASIcontroller/pmt_guard.py). None = off.
        self.grab_signal_check = None
        self.last_grab_signal_lost = False
        self.last_grab_flim_path = None

        FOVres = self.get_val_sendCommand('State.Acq.FOV_default')
        self.FOV_default= [float(val) for val in FOVres.strip('][').split(', ')] 
        self.XMaxVoltage = self.get_val_sendCommand('State.Acq.XMaxVoltage')
        self.YMaxVoltage = self.get_val_sendCommand('State.Acq.YMaxVoltage')
        self.pixelsPerLine = self.get_val_sendCommand('State.Acq.pixelsPerLine')
        self.zoom = self.get_val_sendCommand('State.Acq.zoom')
        self.nSlices = self.get_val_sendCommand('State.Acq.nSlices')
        self.config_ini(ini_path)

    def first_connect_check(self):
        if self.flim.Connected==False:
            self.reconnect()
        print("first_connect_check")
        for i in range(10):
            Reply = self.flim.sendCommand("GetVersion")
            if Reply is not None:
                print(Reply)
                if Reply.find("Version") == -1:
                    print("Version not found")
                    self.reconnect()
                    continue
                else:
                    print("Version found")
                    print("connect_check done, attempt ", i+1, " times")
                    break
                
            else:
                print("first_connect_check failed, attempt ", i+1, " times")
                sleep(0.2)
                self.reconnect()
                continue
        else:
            raise Exception("first_connect_check failed 10 times")

    def xy_zoom1_setting(self):
        config = configparser.ConfigParser()
        print("XYsize_ini_path, ",self.XYsize_ini_path)
        config.read(self.XYsize_ini_path)
        # XYsize_ini_path is a file that contains the XY size of the zoom1
        # [Size]
        # X_zoom1_um=1
        # Y_zoom1_um=1.
        self.FOV_default = float(config['Size']['X_zoom1_um']), float(config['Size']['Y_zoom1_um'])
        self.flim.sendCommand(f"State.Acq.FOV_default = [{self.FOV_default[0]}, {self.FOV_default[1]}]\n")

    def config_ini(self,ini_path):
        if ini_path == 'all_1':
            self.directionMotorX = 1
            self.directionMotorY = 1
            self.directionMotorZ = 1
            self.directionGalvoX = 1
            self.directionGalvoY = 1
            print("all of the direction is 1")
        else:
            assert os.path.exists(ini_path), f"ini_path {ini_path} does not exist"
            config = configparser.ConfigParser()
            self.config=config
            config.read(ini_path)
            self.directionMotorX = int(config['Direction']['MotorX'])
            self.directionMotorY = int(config['Direction']['MotorY'])
            self.directionMotorZ = int(config['Direction']['MotorZ'])
            self.directionGalvoX = int(config['Direction']['GalvoX'])
            self.directionGalvoY = int(config['Direction']['GalvoY'])        
            print("\n\nDirection setting was modified at ",config['ModifiedDate']['Date'],"\n\n")

    def get_filelist(self):
        res = self.flim.sendCommand('GetFullFileName')
        one_file = res[res.find(",")+2:]
        filelist = get_flimfile_list(one_file)
        return(filelist)
    
    
    def example_image(self):
        self.Spine_example=r"C:\Users\Yasudalab\Documents\Tetsuya_Imaging\Spine_example.png"
        self.Dendrite_example=r"C:\Users\Yasudalab\Documents\Tetsuya_Imaging\Dendrite_example.png"
        self.Uncaging_example=r"C:\Users\Yasudalab\Documents\Tetsuya_Imaging\Uncaging_example.png"

    def laser_sync(self):
        res = self.flim.sendCommand("State.Spc.datainfo.syncRate")
        # res = 'State.Spc.datainfo.syncRate = [0, 0]'
        self.syncrate = float(res.split(" = ")[1][1:-1].split(",")[0])
        
    def set_laser1_pow(self,laser_power: int):
        if laser_power>100 or laser_power < 0:
            print("input between 0 to 100")
        else:
            self.flim.sendCommand(f"State.Acq.power = [{laser_power}, 0, 0, 0]\n")

    def set_param(self,RepeatNum,interval_sec,ch_1or2,
                  uncaging_power = 20,
                  LoadSetting=False,SettingPath="",
                  expected_grab_duration_sec=0.5,
                  track_uncaging=False, drift_control=True,
                  ShowUncagingDetection=False, 
                  drift_cont_galvo=False, drift_cont_XY = True,
                  defined_dendrite = False,
                  num_avoid_uncaging_frames = 0):
        self.RepeatNum=RepeatNum
        self.interval_sec=interval_sec
        self.uncaging_power = uncaging_power
        self.ch=ch_1or2-1
        self.track_uncaging=track_uncaging
        self.drift_control=drift_control
        self.ShowUncagingDetection=ShowUncagingDetection
        self.drift_cont_galvo=drift_cont_galvo
        self.expected_grab_duration_sec=expected_grab_duration_sec
        self.drift_cont_XY = drift_cont_XY
        self.num_avoid_uncaging_frames = num_avoid_uncaging_frames
        self.defined_dendrite = defined_dendrite
        
        if LoadSetting==True:
            self.flim.sendCommand(f'LoadSetting, {SettingPath}')
    
    def set_spine_dendrite_from_ini(self, inipath = False):
        folder = self.get_val_sendCommand("State.Files.pathName")
        baseName = self.get_val_sendCommand("State.Files.baseName")
        
        if inipath == False:
            inipath = os.path.join(folder, baseName)[:-1] + ".ini"
        print("inipath, ",inipath)
        spine_zyx, dend_slope, dend_intercept = read_xyz_single(inipath)
        self.Spine_ZYX = spine_zyx
        self.dend_slope = dend_slope
        self.dend_intercept = dend_intercept
        

    def undo_lowmag_stack_z_overshoot(self, z_before_um, tol_um=1.5):
        """Move Z back when a TTL lowmag stack did not return to its start Z.

        Image alignment runs after this and is what should correct real drift.
        Returns True when a corrective move was sent.
        """
        if z_before_um is None:
            return False
        pos = self.get_position(n_samples=1)
        if pos is None or pos[0] is None or pos[2] is None:
            return False
        target = z_after_stack_should_return(z_before_um, pos[2], tol_um)
        if target is None:
            return False
        x, y, z = pos
        print(
            f"Lowmag stack left Z at {z:.2f} um "
            f"({z - float(z_before_um):+.2f} um from before the grab). "
            f"Moving back to {target:.2f} um."
        )
        self.go_to_absolute_pos_motor_checkstate(x, y, target, fast=True)
        return True

    def get_position(self, n_samples=5, sample_interval_sec=0.05):
        """
        Read motor XYZ via GetCurrentPosition.

        n_samples>1 takes a median (legacy robust path). Use n_samples=1 for
        fast scripting when FLIMage SetMotorPosition already waits for settle.
        """
        n_samples = max(1, int(n_samples))
        for i in range(10):
            try:
                x_list = []
                y_list = []
                z_list = []
                for j in range(n_samples):
                    CurrentPos = self.flim.sendCommand('GetCurrentPosition')
                    a, x_str, y_str, z_str = CurrentPos.split(',')
                    x, y, z = float(x_str), float(y_str), float(z_str)
                    x_list.append(x)
                    y_list.append(y)
                    z_list.append(z)
                    if j + 1 < n_samples and sample_interval_sec > 0:
                        sleep(sample_interval_sec)
                x = float(np.median(x_list))
                y = float(np.median(y_list))
                z = float(np.median(z_list))
                return x, y, z
            except Exception:
                print("ERROR 105, Trouble in getting current position")
                self.reconnect()
                print("reconnect done, sleep 10 sec")
                sleep(10)
        try:
            CurrentPos = self.flim.sendCommand('GetCurrentPosition')
            a, x_str, y_str, z_str = CurrentPos.split(',')
            x, y, z = float(x_str), float(y_str), float(z_str)
            return x, y, z
        except Exception:
            print("ERROR 106, Trouble in getting current position")
            return None, None, None
                    
    def go_to_relative_pos_motor(self):
        x,y,z=self.get_position()
        z_str=str(z - self.directionMotorZ * self.relative_zyx_um[0])
        if self.drift_cont_XY == True:
            x_str=str(x - self.directionMotorX * self.relative_zyx_um[2])
            y_str=str(y - self.directionMotorY * self.relative_zyx_um[1])
        else: #leave 
            x_str=str(x)
            y_str=str(y)
        print("drift correction by motor")
        print(f"print SetMotorPosition,{x_str},{y_str},{z_str}")
        self.flim.sendCommand(f"SetMotorPosition,{x_str},{y_str},{z_str}")


    def go_to_relative_pos_motor_checkstate(self, sq_err_thre = 1, 
                                            first_wait_sec = 0.25, 
                                            iter_wait_sec = 0.25,
                                            fast=False):
        """Move by relative_zyx_um. fast=True trusts blocking SetMotorPosition."""
        n_samples = 1 if fast else 5
        if fast:
            first_wait_sec = 0.0
            iter_wait_sec = 0.0
        x,y,z=self.get_position(n_samples=n_samples)

        dest_x = x - self.directionMotorX * self.relative_zyx_um[2]
        dest_y = y - self.directionMotorY * self.relative_zyx_um[1]
        dest_z = z - self.directionMotorZ * self.relative_zyx_um[0]
        x_str=str(dest_x)
        y_str=str(dest_y)
        z_str=str(dest_z)
                
        print(f"print SetMotorPosition,{x_str},{y_str},{z_str}")
        self.flim.sendCommand(f"SetMotorPosition,{x_str},{y_str},{z_str}")
        if first_wait_sec > 0:
            sleep(first_wait_sec)
        
        dest_xyz = np.array([dest_x, dest_y, dest_z])
        recurrent_error_count = 0
        for i in range(2 if fast else 60):
            try:
                currentpos_num2=np.array(self.get_position(n_samples=n_samples))
            except:
                recurrent_error_count += 1
                if recurrent_error_count > 10:
                    self.flim_connect_check()
                continue
            
            diff2 =  currentpos_num2 - dest_xyz
            sum_sq_err2 = (diff2*diff2).sum()
            
            if sum_sq_err2 > sq_err_thre:
                print("Not moved yet . . . . ")
                print(f"{i+2} th trial .....")
                sleep(iter_wait_sec)
                self.flim.sendCommand(f"SetMotorPosition,{x_str},{y_str},{z_str}")                
            else:
                break
        else:
            print(i," times attemps, but could not move stage.")

    def go_to_absolute_pos_motor_checkstate(self,dest_x,dest_y,dest_z, 
                                            sq_err_thre = 10, 
                                            first_wait_sec = 2, 
                                            iter_wait_sec = 1,
                                            fast=False):
        """
        Move stage to absolute XYZ (um).

        Legacy path (fast=False): unused pre-read get_position (5 samples),
        fixed sleep, then poll with 5-sample get_position. Kept for older
        scripts that rely on the long settle.

        Fast path (fast=True): trust remote SetMotorPosition which now blocks
        until movement finishes; then SetCenter once. Optional light verify.
        """
        x_str=str(dest_x)
        y_str=str(dest_y)
        z_str=str(dest_z)

        if fast:
            print(f"print SetMotorPosition,{x_str},{y_str},{z_str} (fast)")
            self.flim.sendCommand(f"SetMotorPosition,{x_str},{y_str},{z_str}")
            dest_xyz = np.array([dest_x, dest_y, dest_z], dtype=float)
            cur_x, cur_y, cur_z = self.get_position(n_samples=1)
            if cur_x is not None:
                current = np.array([cur_x, cur_y, cur_z], dtype=float)
                sum_sq_err = float(((current - dest_xyz) ** 2).sum())
                if sum_sq_err > 2:
                    print(f"Fast motor verify retry (err={sum_sq_err:.2f})")
                    self.flim.sendCommand(f"SetMotorPosition,{x_str},{y_str},{z_str}")
            self.flim.sendCommand('SetCenter')
            print("set center done")
            return

        # Legacy path. Pre-read position is unused (kept for behavior parity).
        x,y,z=self.get_position()
                
        print(f"print SetMotorPosition,{x_str},{y_str},{z_str}")
        self.flim.sendCommand(f"SetMotorPosition,{x_str},{y_str},{z_str}")
        sleep(first_wait_sec)
        
        dest_xyz = np.array([dest_x, dest_y, dest_z])
        for i in range(50):
            currentpos_num2=np.array(self.get_position())
            diff2 =  currentpos_num2 - dest_xyz
            sum_sq_err2 = (diff2*diff2).sum()
            
            if sum_sq_err2 > 2:
                print("Not moved yet . . . . ")
                print(f"{i+2} th trial .....")
                sleep(iter_wait_sec)
                self.flim.sendCommand(f"SetMotorPosition,{x_str},{y_str},{z_str}")
            else:
                break
        #2023/6/6 added. MultiZ imaging after single plane requires this.
        self.flim.sendCommand('SetCenter')
        print("set center done")


    def get_galvo_xy(self):
        for i in range(10):
            try:
                res=self.flim.sendCommand('GetScanVoltageXY')
                x_galvo_now = float(res.split(',')[1])
                y_galvo_now = float(res.split(',')[2])
                return x_galvo_now, y_galvo_now
            except:
                sleep(0.2)
        return None


    def go_to_absolute_pos_um_galvo(self,z_move=False):
        self.flim.sendCommand(f"SetScanMirrorXY_um,{self.relative_zyx_um[2]},{self.relative_zyx_um[1]}")
        if z_move == True:
            self.relative_zyx_um[1]=0
            self.relative_zyx_um[2]=0
            self.go_to_relative_pos_motor()


    def go_to_relative_pos_galvo(self,z_move=False):
        x_galvo_now, y_galvo_now = self.get_galvo_xy()
        x_galvo_next = x_galvo_now - self.directionGalvoX*5*self.relative_zyx_um[2]/self.FOV_default[0]
        y_galvo_next = y_galvo_now - self.directionGalvoY*5*self.relative_zyx_um[1]/self.FOV_default[1]
        x_galvo_str = str(round(x_galvo_next,12))
        y_galvo_str = str(round(y_galvo_next,12))
        if self.drift_cont_XY == True:
            self.flim.sendCommand(f"SetScanVoltageXY,{x_galvo_str},{y_galvo_str}")
            print("y_galvo_now, ",y_galvo_now)
            print("y_galvo_next, ",y_galvo_next)
        if z_move == True:
            self.relative_zyx_um[1]=0
            self.relative_zyx_um[2]=0
            self.go_to_relative_pos_motor()
            
    def get_laser_pulse_rate(self):
        value = self.get_val_sendCommand("State.Spc.datainfo.syncRate")
        try:
            comma_pos = value.find(",")
            if comma_pos <= 1:
                return 0
            laser_pulse_rate = int(value[1:comma_pos])
        except (ValueError, TypeError):
            return 0
        return laser_pulse_rate
        
    def get_val_sendCommand(self,command):
        try:
            Reply = self.flim.sendCommand(command)
        except:
            self.reconnect()
            Reply = self.flim.sendCommand(command)
            
        value = Reply[len(command)+3:]
        try:
            return float(value)
        except:
            return value.replace('"','')
        
    
    def get_01_sendCommand(self,command):
        try:
            Reply = self.flim.sendCommand(command)
        except:
            self.reconnect()
            Reply = self.flim.sendCommand(command)
            
        value = Reply[len(command)+2:]
        return int(value)

    def _quick_connect_once(self):
        """
        Try one fast pipe connection attempt.
        """
        self.flim.startServer()
        # sleep(0.3)
        self.flim.startConnection()
        return self.flim.Connected

    def _fast_connect_or_recover(self):
        """
        Detect connection failure quickly and recover immediately.
        """
        if self._quick_connect_once():
            return True
        print("Quick connect failed. Closing Remote control and retrying...")
        close_remote_control()
        # sleep(0.5)
        self.flim = FLIM_Com(debug_log_mode=self.debug_mode, debug_log_path=self.debug_log_path)
        return self._quick_connect_once()
    
    
    def reconnect(self):
        print("\n - - - Reconnect - - - \n")
        with open(self.error_log_path, "a") as f:
            f.write(f"reconnect, {datetime.now()}")
            for each_command in self.flim.last_commands_queue:
                f.write(f"\n{each_command}")
            f.write("\n\n")
        self.flim = FLIM_Com(debug_log_mode=self.debug_mode, debug_log_path=self.debug_log_path)
        self._fast_connect_or_recover()
        self.flim.print_responses = self.print_responses
        self.flim.messageReceived += FLIM_message_received
        if self.flim.Connected:
            print("\n  Reconnected.  Good Connection now.\n")
            self.flim.sendCommand('SetOverwriteWarningOff')
        else:
            print("ERROR 101 - - - - - - ")
            print("Is FLIMage open?? ")
            self.nowGrabbing=False
            if window_exists_startswith('FLIMage! Version'):
                Exception("FLIMage is open, but cannot respond.")
            else:
                self.error_dict[datetime.now()] = "reconect"
                print("Let me try to open FLIMage...")
                with open(self.error_log_path, "a") as f:
                    f.write(f"open_FLIMage, {datetime.now()}")
                self.open_FLIMage()
                self.reconnect()
    
    def open_FLIMage(self):
        if len(self.error_dict) <= self.max_error_num:
            subprocess.Popen(self.flimage_exe)
            sleep(5)
            for i in range(10):
                # If the stage failed to connect, FLIMage blocks its own splash
                # screen behind a modal "Motor connection problem!!" MessageBox
                # before FLIMageMain ever appears -- dismiss it so startup can
                # proceed instead of looping here until max_error_num is hit.
                if close_motor_connection_error():
                    print("Dismissed 'Motor connection problem!!' dialog.")
                if window_exists_startswith('FLIMage! Version')*window_exists_startswith('FLIM Analysis'):
                    print("FLIMage is opened.")
                    break
                else:
                    print("waiting for FLIMage to open...")
                    sleep(2)
            print("wait for calibration...")
            sleep(5)
        else:
            print(self.error_dict)
            error_str_for_save = ""
            for each_error in self.error_dict:
                error_str_for_save += f"{each_error}: {self.error_dict[each_error]}\n"
            with open(os.path.join(self.folder, self.NameStem+"_error"+datetime.now().strftime("%Y%m%d_%H%M%S")+".txt"), "w") as f:
                f.write(error_str_for_save)
            print("Too many errors. See the error.txt file for details.\n file path: ",os.path.join(self.folder, self.NameStem+"_error"+datetime.now().strftime("%Y%m%d_%H%M%S")+".txt"))
            Exception("Too many errors. See the error.txt file for details.")
            assert False
    
    
    def convert_shifts_pix_to_micro(self, shifts_zyx_pixel):
        x_relative = self.x_um*shifts_zyx_pixel[-1][2]
        y_relative = self.y_um*shifts_zyx_pixel[-1][1]
        z_relative = self.z_um*shifts_zyx_pixel[-1][0]        
        self.relative_zyx_um = [z_relative,y_relative,x_relative]
        
    def append_drift_list(self):
        FileNumber = int(self.flimlist[-1][-8:-5])
        self.Num_zyx_drift[FileNumber]={}
        self.Num_zyx_drift[FileNumber]["z"]=self.z_um*self.shifts_zyx_pixel[-1][0]
        self.Num_zyx_drift[FileNumber]["y"]=self.y_um*self.shifts_zyx_pixel[-1][1]
        self.Num_zyx_drift[FileNumber]["x"]=self.x_um*self.shifts_zyx_pixel[-1][2]
    
    def plot_drift(self,show=True):
        plt.figure(figsize=(4, 3))
        # Change order to plot z last so it's on top
        label_list=["y","x","z"]  # Changed order
        col_dict={"z":"g","y":"k","x":"m"}
        marker_dict = {"z":"$z$", "y":"$y$", "x":"$x$"} 
        size_dict = {"z":50, "y":50, "x":50}  # Increased sizes, z is largest
        # Create filenum_list only once
        filenumber_0th = int(self.flimlist[0][-8:-5])
        self.Num_zyx_drift[filenumber_0th]={}
        for xyz in label_list:
            self.Num_zyx_drift[filenumber_0th][xyz] = 0

        filenum_list = sorted(list(self.Num_zyx_drift.keys()))
        zyx_drift_dict = {}
        for xyz in label_list:
            zyx_drift_dict[xyz] = []
            for EachFileNum in filenum_list:  # Use the same filenum_list for all dimensions
                zyx_drift_dict[xyz].append(self.Num_zyx_drift[EachFileNum][xyz])
        filenum_list = np.array(filenum_list)
        for xyz in label_list:
            zyx_drift_dict[xyz] = np.array(zyx_drift_dict[xyz])
        # Plot lines first
        for xyz in label_list:
            plt.plot(filenum_list, zyx_drift_dict[xyz], c=col_dict[xyz], ls="-", label=xyz)
        # Plot scatter points in reverse order (z last so it's on top)
        for xyz in reversed(label_list):
            plt.scatter(filenum_list, zyx_drift_dict[xyz], 
                       c=col_dict[xyz], 
                       marker=marker_dict[xyz],
                       s=size_dict[xyz],
                       alpha=0.8)  # slightly less transparent
        plt.xlabel("File#")
        plt.ylabel("\u03BCm")
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True)) #show only integer ticks
        plt.legend()

        savepath = os.path.join(self.folder, self.NameStem+"_drift.png")
        print(savepath)
        try:
            plt.savefig(savepath,dpi=300,bbox_inches='tight')
        except:
            print("Error on saving drift plot")
        if show==True:
            plt.show()
            sleep(0.5)
        plt.close();plt.clf();

    def plot_drift_img(self, Tiff_MultiArray):
        # Get Z projections for both time points
        first_t_proj = np.max(Tiff_MultiArray[0], axis=0)  # First time point Z projection
        second_t_proj = np.max(Tiff_MultiArray[1], axis=0)  # Second time point Z projection
        
        # Normalize both projections to 0-1 range for better visualization
        first_t_proj = (first_t_proj - first_t_proj.min()) / (first_t_proj.max() - first_t_proj.min())
        second_t_proj = (second_t_proj - second_t_proj.min()) / (second_t_proj.max() - second_t_proj.min())        
        # Create RGB image
        rgb_img = np.zeros((*first_t_proj.shape, 3))
        # Green channel for first time point
        rgb_img[:,:,1] = first_t_proj
        # Magenta channel (red + blue) for second time point
        rgb_img[:,:,0] = second_t_proj  # Red
        rgb_img[:,:,2] = second_t_proj  # Blue
        
        # Create figure and plot
        plt.figure(figsize=(4, 4))
        plt.imshow(rgb_img)
        plt.title('Z Projection Overlay\nGreen: Reference time point\nMagenta: Query time point')
        plt.axis('off')
        # Save the image
        savepath = os.path.join(self.folder, self.NameStem+"_drift_overlay.png")
        try:
            plt.savefig(savepath, dpi=300, bbox_inches='tight')
            print(f"Saved drift overlay image to: {savepath}")
        except:
            print("Error saving drift overlay image")
        
        plt.show()
        plt.close()

    def align_two_flimfile(self,last_flimNth=-1):
        print("Aligning two FLIM files")
        filelist=[self.flimlist[0],self.flimlist[last_flimNth]]
        print(filelist)
        # FileNum.append(int(flimlist[-1][-8:-5]))
        Tiff_MultiArray, iminfo, relative_sec_list = flim_files_to_nparray(filelist,ch=self.ch)
        self.shifts_zyx_pixel, self.Aligned_4d_array=Align_4d_array(
            Tiff_MultiArray, iminfo=iminfo
        )
        self.x_um, self.y_um, self.z_um = get_xyz_pixel_um(iminfo)
        
        self.convert_shifts_pix_to_micro(self.shifts_zyx_pixel)
        self.append_drift_list()
        if self.bool_show_drift_after_align==True:
            self.plot_drift_img(Tiff_MultiArray)

    def align_2dframe_with_3d(self,ref_t=0,query_t=-1,
                              predefined_Z = False):
        StackFilePath=self.flimlist[ref_t]
        SinglePlaneFilePath=self.flimlist[query_t]
        Z_plane,single_shift,Aligned_TYX_array = single_plane_align_with3dstack_flimfile(StackFilePath,
                                                                                         SinglePlaneFilePath,
                                                                                         ch=self.ch,
                                                                                         predefined_Z = predefined_Z,
                                                                                         Z_plane = self.Spine_ZYX[0])
        self.Z_plane = Z_plane
        self.single_shift = single_shift
        self.Aligned_TYX_array = Aligned_TYX_array
        
        self.shifts_zyx_pixel = [[0,0,0],[self.Z_plane-self.Spine_ZYX[0],
                                     single_shift[0],single_shift[1]]]

        # self.convert_shifts_pix_to_micro(self.shifts_zyx_pixel)
        

    def _next_flim_path(self) -> str | None:
        """Path FLIMage will write on the next grab, from the current file state."""
        try:
            folder = str(self.get_val_sendCommand("State.Files.pathName")).strip().strip('"')
            base = str(self.get_val_sendCommand("State.Files.baseName")).strip().strip('"')
            counter = int(float(self.get_val_sendCommand("State.Files.fileCounter")))
        except Exception as exc:
            print("Could not determine the next FLIM path:", repr(exc), flush=True)
            return None
        if not folder or not base:
            return None
        return os.path.join(folder, f"{base}{counter:03d}.flim")

    def _stop_stuck_grab(self, elapsed: float) -> None:
        """StopGrab, then kill FLIMage if the grab does not end."""
        wait_sec = float(os.environ.get("FLIMAGE_STOP_GRAB_WAIT_SEC", "5"))
        print(
            f"Grab still running after {elapsed:.0f} s. Sending StopGrab.",
            flush=True,
        )
        origin = monotonic()

        def send_stop() -> None:
            self.flim.sendCommand("StopGrab")

        def is_grabbing() -> int:
            return self.get_01_sendCommand("IsGrabbing")

        outcome = release_stuck_grab(
            send_stop,
            is_grabbing,
            sleep_fn=sleep,
            clock=lambda: monotonic() - origin,
            stop_wait_sec=wait_sec,
            kill=lambda: kill_process(target_name="FLIMage.exe"),
            screenshot=lambda: pyautogui.hotkey("winleft", "printscreen"),
        )
        if outcome == "stopped":
            print(
                "StopGrab ended the grab. This acquisition is still a failure.",
                flush=True,
            )
            return
        print(
            "Grab still running after StopGrab. Killing FLIMage and reconnecting.",
            flush=True,
        )
        self.reconnect()

    def acquisition_include_connect_wait(self,
                                         sleep_every_sec=0.5, 
                                         overwrite_warning_click_yes=False,
                                         return_failure=False,
                                         max_waiting_sec=None,
                                         expected_flim_path=None):
        self.flim_connect_check()
        self.last_grab_signal_lost = False
        if expected_flim_path is None:
            expected_flim_path = self._next_flim_path()
        self.last_grab_flim_path = expected_flim_path
        self.flim.sendCommand('StartGrab')
        if overwrite_warning_click_yes:
            print("click yes in overwrite warning")
            sleep(1)
            close_overwrite_warning(find_yes=True)  #close overwrite warning
        success = self.wait_while_grabbing(
            sleep_every_sec=sleep_every_sec,
            max_waiting_sec=max_waiting_sec,
            expected_flim_path=expected_flim_path,
        )
        if success:
            print("Acquisition successful")
            self._check_grab_signal(expected_flim_path)
        else:
            if return_failure:
                return False
            print("Acquisition failed. Reconnecting...")
            self.flim.sendCommand('SetCenter') #better then nothing.
            self.acquisition_include_connect_wait(
                sleep_every_sec=sleep_every_sec,
                overwrite_warning_click_yes=True,
                max_waiting_sec=max_waiting_sec,
                expected_flim_path=expected_flim_path,
            )
            

    def _check_grab_signal(self, flim_path) -> None:
        """Set last_grab_signal_lost from grab_signal_check (no-op when it is None)."""
        check = getattr(self, "grab_signal_check", None)
        if check is None or not flim_path or not os.path.isfile(flim_path):
            return
        try:
            self.last_grab_signal_lost = not check(flim_path)
        except Exception as exc:
            print("Grab signal check failed:", repr(exc), flush=True)

    def acquisition_include_connect_wait_short(self,sleep_every_sec=0.1):
        self.acquisition_include_connect_wait(sleep_every_sec=sleep_every_sec,
                                              overwrite_warning_click_yes=False)
        
    def flim_connect_check(self):
        if self.flim.Connected==False:
            self.reconnect()
        first = True
        print("flim_connect_check")
        while True:
            repeat_count = 0
            if self.check_pulse_rate == False:
                break
            else:
                pulse_rate = self.get_laser_pulse_rate()
                if pulse_rate < 70*10**6:
                    if first:
                        first = False
                        print("pulse_rate", pulse_rate)
                        #send email and slack message
                        try:
                            webhook_url = read_slack_webhook_url(SLACK_WEBHOOK_TXT_PATH)
                            send_slack_notification(webhook_url, message = f"pulse_rate: {pulse_rate}")
                        except:
                            print("Error sending slack message")
                        start_repeat_time = datetime.now()
                        print()
                    else:
                        print(".", end="")
                        repeat_count += 1
                    if repeat_count% 100 == 0:
                        print
                        print("Second start_repeat_time", datetime.now() - start_repeat_time)
                        break
                    # sleep(1)
                else:
                    break
        return True
    
    def wait_while_grabbing(self, sleep_every_sec=0.2, max_waiting_sec=None,
                            expected_flim_path=None):
        """Wait until FLIMage is not grabbing.

        Success requires IsGrabbing == 0 before the time limit. Reaching the
        limit, or ending a poll loop, is not success. The limit is not
        interval_sec. When max_waiting_sec is omitted it is
        resolve_grab_timeout_sec (300 s, or FLIMAGE_GRAB_TIMEOUT_SEC).

        On timeout, StopGrab is sent. If FLIMage is still grabbing a few
        seconds later, FLIMage is killed and the pipe is reconnected.

        Args:
            sleep_every_sec: pause between IsGrabbing polls.
            max_waiting_sec: explicit limit. None uses the default resolver.
            expected_flim_path: when set, success also requires this file to
                appear within FLIMAGE_GRAB_FILE_WAIT_SEC (default 5 s).

        Returns:
            True only when the grab has stopped and, if requested, the file exists.
        """
        if max_waiting_sec is None:
            max_waiting_sec = resolve_grab_timeout_sec(
                getattr(self, "expected_grab_duration_sec", 0) or 0
            )
        max_waiting_sec = float(max_waiting_sec)
        print(
            f"Waiting for grab to finish (limit {max_waiting_sec:.0f} s)",
            flush=True,
        )
        origin = monotonic()

        def clock() -> float:
            return monotonic() - origin

        lead = grab_wait_lead_sec(
            getattr(self, "expected_grab_duration_sec", 0) or 0
        )
        if lead > 0:
            sleep(lead)

        progress = {"mark": 0}

        def sleep_fn(seconds: float) -> None:
            sleep(seconds)
            print(" - ", end="", flush=True)
            elapsed = clock()
            mark = int(elapsed // 30)
            if mark > progress["mark"]:
                progress["mark"] = mark
                print(f"\nStill grabbing after {int(elapsed)} s", flush=True)

        finished, reason = poll_until_grab_stops(
            lambda: self.get_01_sendCommand("IsGrabbing"),
            timeout_sec=max_waiting_sec,
            sleep_every_sec=sleep_every_sec,
            clock=clock,
            sleep_fn=sleep_fn,
            on_timeout=self._stop_stuck_grab,
        )
        if reason == "query_failed":
            print("ERROR on getting a reply for 'IsGrabbing'. Reconnecting.", flush=True)
            self.reconnect()
            print("\n *** END wait_while_grabbing *** \n")
            return False
        if not finished:
            print("\n *** END wait_while_grabbing *** \n")
            return False
        print("BREAK wait_while_grabbing")
        if expected_flim_path:
            file_wait = float(os.environ.get("FLIMAGE_GRAB_FILE_WAIT_SEC", "5"))
            file_origin = monotonic()
            appeared = wait_until_path_exists(
                expected_flim_path,
                timeout_sec=file_wait,
                clock=lambda: monotonic() - file_origin,
                sleep_fn=sleep,
                exists=os.path.isfile,
            )
            if not appeared:
                print(
                    "Grab finished but file is missing:",
                    expected_flim_path,
                    flush=True,
                )
                print("\n *** END wait_while_grabbing *** \n")
                return False
        print("\n *** END wait_while_grabbing *** \n")
        return True

    def send_uncaging_pos(self):
        self.flim.sendCommand(f"SetUncagingLocation, {self.uncaging_x}, {self.uncaging_y}")
    
    def wait_until_next(self,each_acquisition_from,sleep_every_sec=0.01):
        # print("wait from ",datetime.now()-each_acquisition_from)
        remainingSeconds = -1234
        previous_sec = -9876
        for i in range(int(self.interval_sec/sleep_every_sec)):
            each_acquisition_len=(datetime.now()-each_acquisition_from)
            if each_acquisition_len.seconds>=self.interval_sec:
                try:
                    self.uncaging_each.append(each_acquisition_len.total_seconds())
                except:
                    pass
                break
            
            if self.showWindow ==True:
                if remainingSeconds != int(each_acquisition_len.seconds - self.interval_sec):
                    remainingSeconds = int(self.interval_sec - each_acquisition_len.seconds)
                    if remainingSeconds != previous_sec:
                        previous_sec = remainingSeconds
                        try:
                            self.TxtWind.udpate(f"Time {str(remainingSeconds).rjust(3)} ".ljust(10))
                        except:
                            print("No tkinter window.", f" Reamining seconds: {remainingSeconds} ")
            sleep(sleep_every_sec)
            
            
    def define_uncagingPoint(self):
        # print("define uncaging point")
        # self.wait_while_grabbing()
        # print("END waiting")
        
        Tiff_MultiArray, iminfo, relative_sec_list = flim_files_to_nparray([self.flimlist[0]],ch=self.ch)
        FirstStack=Tiff_MultiArray[0]
        
        text = "Click the center of the spine you will stimulate. (Not the uncaging position itself)"
        z,y,x = threeD_array_click(FirstStack,text,
                                 SampleImg=self.Spine_example,ShowPoint=False)
        
        maxproj_aroundZ=FirstStack[max(0,z-self.cuboid_ZYX[0]):min(FirstStack.shape[1]-1,z+self.cuboid_ZYX[0]+1),:,:].max(axis=0)

        text2 = "Click the dendrite near the selected spine"
        while True:
            z_dend,y_dend,x_dend = threeD_array_click(maxproj_aroundZ,text2,
                                                    SampleImg=self.Dendrite_example,ShowPoint=True,ShowPoint_YX=[y,x])
            if abs(y_dend-y)<self.cuboid_ZYX[1] and abs(x_dend-x)<self.cuboid_ZYX[2]:
                break
            else:
                text2 = "Click the dendrite, which MUST be near the spine"
        
        self.Spine_ZYX=[z,y,x]
        self.Dendrite_ZYX=[z_dend,y_dend,x_dend]
        self.uncaging_x=x
        self.uncaging_y=y
        
        print("\n\n\n","self.Spine_ZYX=",self.Spine_ZYX)
        print("self.Dendrite_ZYX=",self.Dendrite_ZYX,"\n\n\n\n")

        
        
    def AlignSmallRegion(self):
        if False:
            TrimmedAroundSpine=FLIMageCont.Aligned_4d_array[
                                                    :,
                                                    FLIMageCont.Spine_ZYX[0]-FLIMageCont.cuboid_ZYX[0] : FLIMageCont.Spine_ZYX[0]+FLIMageCont.cuboid_ZYX[0] +1,
                                                    FLIMageCont.Spine_ZYX[1]-FLIMageCont.cuboid_ZYX[1] : FLIMageCont.Spine_ZYX[1]+FLIMageCont.cuboid_ZYX[1] +1,
                                                    FLIMageCont.Spine_ZYX[2]-FLIMageCont.cuboid_ZYX[2] : FLIMageCont.Spine_ZYX[2]+FLIMageCont.cuboid_ZYX[2] +1,
                                                    ]        
            FLIMageCont.shifts_fromSmall, FLIMageCont.Small_Aligned_4d_array=Align_4d_array(TrimmedAroundSpine)
        
        TrimmedAroundSpine=self.Aligned_4d_array[
                                                :,
                                                self.Spine_ZYX[0]-self.cuboid_ZYX[0] : self.Spine_ZYX[0]+self.cuboid_ZYX[0] +1,
                                                self.Spine_ZYX[1]-self.cuboid_ZYX[1] : self.Spine_ZYX[1]+self.cuboid_ZYX[1] +1,
                                                self.Spine_ZYX[2]-self.cuboid_ZYX[2] : self.Spine_ZYX[2]+self.cuboid_ZYX[2] +1,
                                                ]
        
        self.shifts_fromSmall, self.Small_Aligned_4d_array=Align_4d_array(TrimmedAroundSpine)


    def AlignSmallRegion_2d(self):
        print("self.Spine_ZYX",self.Spine_ZYX)
        print("self.cuboid_ZYX",self.cuboid_ZYX)
        
        TrimmedAroundSpine=self.Aligned_TYX_array[:,
                                                  int(self.Spine_ZYX[1]-self.cuboid_ZYX[1]):int(self.Spine_ZYX[1]+self.cuboid_ZYX[1]),
                                                  int(self.Spine_ZYX[2]-self.cuboid_ZYX[2]):int(self.Spine_ZYX[2]+self.cuboid_ZYX[2]),
                                                ]
        self.shifts_2d_fromSmall, self.Small_Aligned_3d_array=Align_3d_array(TrimmedAroundSpine)
        
        changeto3dlist=[[0,0,0],
                        [0,self.shifts_2d_fromSmall[-1][0],self.shifts_2d_fromSmall[-1][1]]]
        # for eachshift in self.shifts_2d_fromSmall:
        #     changeto3dlist.append(list(eachshift))
        print(np.array(changeto3dlist))
        self.shifts_fromSmall = np.array(changeto3dlist)


    def Align_2d_images_aroundspine(self):        
        TrimmedAroundSpine=self.Aligned_TYX_array[
                                                :,
                                                self.Spine_ZYX[1]-self.cuboid_ZYX[1]:self.Spine_ZYX[1]+self.cuboid_ZYX[1],
                                                self.Spine_ZYX[2]-self.cuboid_ZYX[2]:self.Spine_ZYX[2]+self.cuboid_ZYX[2],
                                                ]
        self.shifts_2d_fromSmall, self.Small_Aligned_3d_array=Align_3d_array(TrimmedAroundSpine)
        
        changeto3dlist=[[0,0,0],
                        [0,self.shifts_2d_fromSmall[-1][0],self.shifts_2d_fromSmall[-1][1]]]
        
        print(np.array(changeto3dlist))
        self.shifts_fromSmall = np.array(changeto3dlist)


    def analyze_uncaging_point(self,threshold_coordinate=0.5,Gaussian_pixel=3):
        
        max_proj=self.Small_Aligned_4d_array[-1].max(axis=0)
        first_max_proj=self.Small_Aligned_4d_array[0].max(axis=0)
        self.SpinePlaneImg=self.Small_Aligned_4d_array[-1,self.cuboid_ZYX[0],:,:]
        # single_plane_img = self.Small_Aligned_4d_array[self.cuboid_ZYX[0],:,:]
        blur = cv2.GaussianBlur(max_proj,(Gaussian_pixel,Gaussian_pixel),0)
        first_max_proj_blurred = cv2.GaussianBlur(first_max_proj,(Gaussian_pixel,Gaussian_pixel),0)
        self.blur=blur
        self.max_proj=max_proj
        
        if self.defined_dendrite == False:
            dend_coord = [self.cuboid_ZYX[1] - (self.Spine_ZYX[1]-self.Dendrite_ZYX[1]),
                          self.cuboid_ZYX[2] - (self.Spine_ZYX[2]-self.Dendrite_ZYX[2])]
            # Threshold =  min(blur[self.cuboid_ZYX[1],self.cuboid_ZYX[2]],blur[dend_coord[0],dend_coord[1]])*threshold_coordinate
            Threshold =  min(first_max_proj_blurred[self.cuboid_ZYX[1],self.cuboid_ZYX[2]],
                             first_max_proj_blurred[dend_coord[0],dend_coord[1]])*threshold_coordinate
            ret3,th3 = cv2.threshold(blur,Threshold,255,cv2.THRESH_BINARY)
            label_img = label(th3)                
            self.binary_include_dendrite=np.zeros(label_img.shape)
       
            for each_label in range(1,label_img.max()+1):
                if label_img[dend_coord[0],dend_coord[1]] == each_label:
                    self.binary_include_dendrite[label_img==each_label]=1
                    
            if self.binary_include_dendrite.max() == 0:
                print("\n\n ERROR 102,  Cannot find dendrite \n No update in uncaging position. \n")
            
            else:
                regions = regionprops(label(self.binary_include_dendrite))
                self.props=regions[0]
                self.binarized=th3>0
                self.find_best_point()
                
        elif self.defined_dendrite == True:
            Threshold = blur[self.cuboid_ZYX[1],self.cuboid_ZYX[2]]*threshold_coordinate
            print(Threshold)
            ret3,th3 = cv2.threshold(blur,Threshold,255,cv2.THRESH_BINARY)
                
            self.binary_include_dendrite=th3
            self.binarized=th3
            self.find_best_point_by_slope(ignore_stage_drift = self.drift_control)
            pass       
            
      
    
    def analyze_uncaging_point_from_singleplane(self, single_plane_YXarray,
                                               threshold_coordinate=0.5,Gaussian_pixel=3):

        blur = cv2.GaussianBlur(single_plane_YXarray,(Gaussian_pixel,Gaussian_pixel),0)
        Threshold = blur[self.Spine_ZYX[1],self.Spine_ZYX[2]]*threshold_coordinate
        print(" x, y, Threshold",self.Spine_ZYX[1],self.Spine_ZYX[2],Threshold)
        ret3,th3 = cv2.threshold(blur,Threshold,255,cv2.THRESH_BINARY)
        label_img = label(th3)
        
        self.binary_include_dendrite=np.zeros(label_img.shape)
        for each_label in range(1,label_img.max()+1):
            if label_img[self.Spine_ZYX[1],self.Spine_ZYX[2]] == each_label:
                self.binary_include_dendrite[label_img==each_label]=1
                
        if self.binary_include_dendrite.max() == 0:
            print("\n\n ERROR 104,  Cannot find spine \n No update in uncaging position. \n")
    
        return 

    def find_best_point_dend_ori_given(self, direction, dend_orientation,
                                       uncaging_Y, uncaging_X,
                                       ignore_stage_drift=False):
        maxY,maxX = self.binary_include_dendrite.shape
        candi_y, candi_x = uncaging_Y, uncaging_X
        for i in range(1002):
            if self.binary_include_dendrite[int(candi_y),int(candi_x)]>0:
                candi_x = candi_x + math.cos(dend_orientation)*direction
                candi_y = candi_y - math.sin(dend_orientation)*direction
                if candi_y>=maxY or candi_x >=maxY or candi_x<=0 or candi_y<=0:
                    print("Could not find spine head")
                    candi_y, candi_x = uncaging_Y, uncaging_X
                    break
                
                # print("candi_x,candi_y",candi_x,candi_y)
            else:
                # Assuming that x and y have same resolution
                distance_pixel = self.SpineHeadToUncaging_um/self.x_um
                candi_x = candi_x + math.cos(dend_orientation)*direction*distance_pixel
                candi_y = candi_y - math.sin(dend_orientation)*direction*distance_pixel
                # print("distance_pixel,candi_x,candi_y",distance_pixel,candi_x,candi_y)
                break
        if i > 1000:
            print("Error 113 - -  ")
            candi_x, candi_y = self.cuboid_ZYX[2],self.cuboid_ZYX[1]
        
        self.candi_x = candi_x
        self.candi_y = candi_y

        if ignore_stage_drift==False:
            self.uncaging_x = candi_x - self.shifts_zyx_pixel[-1][2] - self.shifts_fromSmall[-1][2]
            self.uncaging_y = candi_y - self.shifts_zyx_pixel[-1][1] - self.shifts_fromSmall[-1][1]
        else:
            self.uncaging_x = candi_x - self.shifts_fromSmall[-1][2]
            self.uncaging_y = candi_y - self.shifts_fromSmall[-1][1]
    
        
    def analyze_uncaging_point_TYX(self,threshold_coordinate=0.5,Gaussian_pixel=3,
                                   dend_slope_intercept = False):
        single_plane = self.Small_Aligned_3d_array[-1]
        self.SpinePlaneImg=single_plane
        # single_plane_img = self.Small_Aligned_4d_array[self.cuboid_ZYX[0],:,:]
        blur = cv2.GaussianBlur(single_plane,(Gaussian_pixel,Gaussian_pixel),0)
        self.blur=blur
        
        Threshold = blur[self.cuboid_ZYX[1],self.cuboid_ZYX[2]]*threshold_coordinate
        print(Threshold)
        ret3,th3 = cv2.threshold(blur,Threshold,255,cv2.THRESH_BINARY)
            
        self.binary_include_dendrite=th3
        self.binarized=th3
        
        if self.binary_include_dendrite.max() == 0:
            print("\n\n ERROR 104,  Cannot find spine \n No update in uncaging position. \n")
        
        else:
            regions = regionprops(label(self.binary_include_dendrite))
            self.props=regions[0]
            
            if self.drift_control==False:
                ignore_stage_drift=False
            else:
                ignore_stage_drift=True
                
            if dend_slope_intercept == False:
                self.find_best_point(TwoD=True, ignore_stage_drift=ignore_stage_drift)
            elif dend_slope_intercept == True:
                self.find_best_point_by_slope(ignore_stage_drift=ignore_stage_drift)
        
        
    def find_best_point(self,TwoD=False, ignore_stage_drift=False):

        if TwoD==False:
            orientation = self.props.orientation
            y0,x0 = self.props.centroid
            self.orientation_based_on_3d = orientation
            self.dendrite_Centroid=[y0,x0]
            
        else:
            try:
                orientation = self.orientation_based_on_3d
                y0,x0 = self.dendrite_Centroid[0],self.dendrite_Centroid[1]
            except:
                orientation = self.props.orientation  
                y0,x0 = self.props.centroid
            
        candi_x, candi_y = self.cuboid_ZYX[2],self.cuboid_ZYX[1]

        ## Those x(y)_moved are used only for the calculation of the vector
        ## from dendrite center to spine. Uncaging spot will be calculated
        ## based on this vector.
        x_moved = x0 - self.cuboid_ZYX[2]
        y_moved = y0 - self.cuboid_ZYX[1]

        x_rotated = x_moved*math.cos(orientation) - y_moved*math.sin(orientation)

        if x_rotated<=0:
            direction = 1
        else:
            direction = -1

        # while True:
        for i in range(1000):
            try:
                if self.binarized[int(candi_y),int(candi_x)]>0:
                    candi_x = candi_x + math.cos(orientation)*direction
                    candi_y = candi_y - math.sin(orientation)*direction
                else:
                    # Assuming that x and y have same resolution
                    distance_pixel = self.SpineHeadToUncaging_um/self.x_um
                    candi_x = int(candi_x + math.cos(orientation)*direction*distance_pixel)
                    candi_y = int(candi_y - math.sin(orientation)*direction*distance_pixel)
                    break
            except:
                pass
        
        if i > 990:
                print("Error 103 - -  ")
                candi_x, candi_y = self.cuboid_ZYX[2],self.cuboid_ZYX[1]
        
        self.candi_x = candi_x
        self.candi_y = candi_y

        if ignore_stage_drift==False:
            self.uncaging_x=self.Spine_ZYX[2]-self.cuboid_ZYX[2] +candi_x - self.shifts_zyx_pixel[-1][2] - self.shifts_fromSmall[-1][2]
            self.uncaging_y=self.Spine_ZYX[1]-self.cuboid_ZYX[1] +candi_y - self.shifts_zyx_pixel[-1][1] - self.shifts_fromSmall[-1][1]
        else:
            self.uncaging_x=self.Spine_ZYX[2]-self.cuboid_ZYX[2] +candi_x - self.shifts_fromSmall[-1][2]
            self.uncaging_y=self.Spine_ZYX[1]-self.cuboid_ZYX[1] +candi_y - self.shifts_fromSmall[-1][1]

        # print("\n self.shifts_zyx_pixel - - \n", self.shifts_zyx_pixel)
        # print("\n self.shifts_fromSmall - - \n", self.shifts_fromSmall)


        
    def find_best_point_by_slope(self,
                                 ignore_stage_drift=True):
        spine_x, spine_y = self.Spine_ZYX[2], self.Spine_ZYX[1]
        dend_slope, dend_intercept = self.dend_slope, self.dend_intercept
       
        x_intersection, y_intersection = perpendicular_intersection(
                                            spine_x, spine_y, 
                                            dend_slope, dend_intercept)
       
        vector_x = spine_x - x_intersection
        vector_y = spine_y - y_intersection
        len_vector = (vector_x**2 + vector_y**2)**0.5

        norm_vector_x = vector_x / len_vector
        norm_vector_y = vector_y / len_vector
        self.vector_yx = [vector_y, vector_x]
        print("norm_vector_x", norm_vector_x)
        print("norm_vector_y", norm_vector_y)
        
        print("spine_x",spine_x)
        print("spine_y",spine_y)
        print("vector_x",vector_x)
        print("vector_y",vector_y)
        
        print("x_intersection",x_intersection)
        print("y_intersection",y_intersection)
        print("len_vector",len_vector)
                
        print("self.vector_yx", self.vector_yx)
        
        candi_x, candi_y = self.cuboid_ZYX[2],self.cuboid_ZYX[1]

        for i in range(1000):
            
            try:
                if self.binarized[int(candi_y),int(candi_x)]>0:
                    candi_x = candi_x + norm_vector_x/3
                    candi_y = candi_y + norm_vector_y/3
                    print("candidate xy:", candi_x, candi_y)
                else:
                    distance_pixel = self.SpineHeadToUncaging_um/self.x_um
                    candi_x = int(candi_x + norm_vector_x * distance_pixel)
                    candi_y = int(candi_y + norm_vector_y * distance_pixel)
                    print("found interface xy:", candi_x, candi_y)
                    break
            except:
                print("Error - - - Could not find candidate. Binarized ")
                candi_x, candi_y = self.cuboid_ZYX[2],self.cuboid_ZYX[1]
                break
        
        if i > 990:
                print("Error 104 - -  could not find spine boundary")
                candi_x, candi_y = self.cuboid_ZYX[2],self.cuboid_ZYX[1]
        
        self.candi_x = candi_x
        self.candi_y = candi_y

        if ignore_stage_drift==False:
            print("stage drift ignored. \n\n So put that info at uncaging pos")
            self.uncaging_x = self.Spine_ZYX[2] - self.cuboid_ZYX[2] + candi_x - self.shifts_zyx_pixel[-1][2] - self.shifts_fromSmall[-1][2]
            self.uncaging_y = self.Spine_ZYX[1] - self.cuboid_ZYX[1] + candi_y - self.shifts_zyx_pixel[-1][1] - self.shifts_fromSmall[-1][1]
        else:
            print("stage drift done. \n\n So put that info will not be included calc for uncaging pos")
            self.uncaging_x = self.Spine_ZYX[2] - self.cuboid_ZYX[2] + candi_x - self.shifts_fromSmall[-1][2]
            self.uncaging_y = self.Spine_ZYX[1] - self.cuboid_ZYX[1] + candi_y - self.shifts_fromSmall[-1][1]

        # print("\n self.shifts_zyx_pixel - - \n", self.shifts_zyx_pixel)
        # print("\n self.shifts_fromSmall - - \n", self.shifts_fromSmall)



    def go_to_uncaging_plane_z_assign(self,uncaging_Z):
        print("go_to_uncaging_plane")
        z = uncaging_Z
        NumZ = self.Aligned_4d_array.shape[1]
        z_move_um =  - self.z_um * (z -(NumZ - 1)/2)
        print("z_move_um ",z_move_um)
        self.relative_zyx_um = [z_move_um, 0, 0]
        self.go_to_relative_pos_motor_checkstate(first_wait_sec = 0.5,
                                                 iter_wait_sec = 0.25)


    def go_to_uncaging_plane(self):
        # sleep(2)
        print("go_to_uncaging_plane")
        z=self.Spine_ZYX[0]
        NumZ = self.Aligned_4d_array.shape[1]
        z_move_um =  - self.z_um * (z -(NumZ - 1)/2)
        z_relative = self.z_um*self.shifts_zyx_pixel[-1][0]
        print("z_move_um ",z_move_um)
        print("z_relative ",z_relative)
        self.relative_zyx_um = [z_move_um + z_relative,0,0]
        print(self.relative_zyx_um)
        self.go_to_relative_pos_motor()
        # self.uncaging_relativeZ_moved = z_move_um
        # sleep(2)


    def back_to_stack_plane(self):
        print("back_to_stack_plane")
        z=self.Spine_ZYX[0]
        NumZ = self.Aligned_4d_array.shape[1]
        z_move_um =  - self.z_um * (z -(NumZ + 1)/2)
        self.relative_zyx_um = [-z_move_um,0,0]
        print(self.relative_zyx_um)
        self.go_to_relative_pos_motor()
        # sleep(0.4)
        self.flim.sendCommand('SetCenter') #This is required. Otherwize, Z stage movement do not affect the Z stack center.
        # sleep(0.4)
        
        
    def drift_cont_single_plane(self,xy_stage_move=True,
                                z_stage_move=False):
        z=self.Spine_ZYX[0]
        shift_z = (self.Z_plane - z)

        if z_stage_move==True:
            temporary_shift_z = shift_z
        else:
            temporary_shift_z = 0
        
        if xy_stage_move==False:
            self.convert_shifts_pix_to_micro([[0,0,0],[temporary_shift_z,0,0]])
        else:
            self.convert_shifts_pix_to_micro([[0,0,0],[temporary_shift_z,
                                    self.single_shift[0],
                                    self.single_shift[1]]])

        self.append_drift_list()
        self.go_to_relative_pos_galvo(z_move=True)
        
        if xy_stage_move==False:
            self.convert_shifts_pix_to_micro([[0,0,0],[shift_z,
                                    self.single_shift[0],
                                    self.single_shift[1]]])
            
    def set_uncaging_power(self,power_percent):
        if power_percent not in range(101):
            raise Exception("power_percent should be integer and from 0 to 100.")
        else:
            self.flim.sendCommand(f"State.Uncaging.Power = {power_percent}")
            
          
    def acquire_independent(self):
        if self.num_avoid_uncaging_frames > 0:
            self.flim.sendCommand("Uncaging, 0")
            
        for NthAc in range(self.RepeatNum):
            self.NthAc=NthAc
            print("NthAc - - - - ,",NthAc)
            each_acquisition_from = datetime.now()
            
            self.wait_stop_acquisition_python()
            
            self.nowGrabbing=True
            if NthAc == self.num_avoid_uncaging_frames:
                self.flim.sendCommand("Uncaging, 1")
                
            self.flim.sendCommand('StartGrab')
            self.wait_while_grabbing(sleep_every_sec=0.2)
            self.nowGrabbing=False
            sleep(0.5)
            if NthAc < self.RepeatNum-1:
                self.wait_until_next(each_acquisition_from)
        self.loop=False
        
    def wait_stop_acquisition_python(self):
         print("wait_stop_acquisition_python")
         while self.stop_acquisition==True:
             sleep(0.01)
         print('break  wait_stop_acquisition_python')
         
    def wait_grab_status_python(self):
        print("wait_grab_status_python")
        while self.nowGrabbing==True:
            sleep(0.01)
        print('break  wait_grab_status_python')
    
    
    def set_xyz_um(self, iminfo):
        self.x_um, self.y_um, self.z_um = get_xyz_pixel_um(iminfo)


    def drift_uncaging_process(self, dend_slope_intercept = False):
        self.flimlist=glob.glob(os.path.join(self.folder,f"{self.NameStem}*.flim"))

        if self.x_um == 0:
            Tiff_MultiArray, iminfo, relative_sec_list = flim_files_to_nparray([self.flimlist[0]],ch=self.ch)
            # self.x_um, self.y_um, self.z_um = get_xyz_pixel_um(iminfo)
            self.set_xyz_um(iminfo)

        checkedNth = -1
        for i in range(6000):
            if self.loop==False:
                print("BREAK  drift_uncaging_process")
                break
            # print("DRIFT CHECK, ",i)
            
            if self.NthAc>0 and checkedNth!=self.NthAc:
                checkedNth=self.NthAc
                query_t=-1
                print("Do ")
                
                self.wait_grab_status_python()
                self.flimlist=glob.glob(os.path.join(self.folder,f"{self.NameStem}*.flim"))
                #try to omit this
                self.align_2dframe_with_3d(query_t=query_t,
                                           predefined_Z = True)
                self.stop_acquisition=True
                
                if self.drift_control==True:
                    self.drift_cont_single_plane(xy_stage_move=True)
                # self.flim_connect_check()
                
                if self.track_uncaging==True:
                    self.AlignSmallRegion_2d()
                    self.analyze_uncaging_point_TYX(dend_slope_intercept = dend_slope_intercept)
                    self.send_uncaging_pos()
            
                self.stop_acquisition=False
                if dend_slope_intercept == False:
                    plot_uncaging_point(self.props, self.binarized, self.blur, self.SpinePlaneImg, 
                                                    self.candi_y, self.candi_x, self.cuboid_ZYX)
                elif dend_slope_intercept == True:
                    plot_uncaging_point_dend_slope(vector_yx = self.vector_yx, 
                                                   binary = self.binarized, 
                                                   blur = self.blur, 
                                                   image = self.SpinePlaneImg,
                                                   candi_y = self.candi_y, 
                                                   candi_x = self.candi_x,
                                                   cuboid_ZYX = self.cuboid_ZYX)

            else:
                sleep(0.3)
                
        print("thread2 while loop end")


    def start_repeat_short_for_rotate(self,each_lowhigh_instance,
                           uncaging_Z,
                           uncaging_Xlist, 
                           uncaging_Ylist,
                           direction_list,
                           orientation_list):
        
        self.start=datetime.now()
        
        self.folder = self.get_val_sendCommand("State.Files.pathName")
        self.NameStem = self.get_val_sendCommand("State.Files.baseName")
        self.childname = self.NameStem + str(int(self.get_val_sendCommand("State.Files.fileCounter"))).zfill(3)+".flim"
        self.uncaging_each=[]
        
        thread1 = threading.Thread(target=self.acquire_independent)
        self.stop_acquisition=False
        self.nowGrabbing=True
        self.NthAc = 0
        
        thread1.start()
        self.loop=True
        
        # self.drift_uncaging_process()
        
        modified_uncaging_xlist = []
        modified_uncaging_ylist = []
        
        for uncaging_X, uncaging_Y, direction, dend_orientation in zip(uncaging_Xlist, 
                                                                       uncaging_Ylist,
                                                                       direction_list,
                                                                       orientation_list):
            self.Spine_ZYX = [uncaging_Z, int(uncaging_Y), int(uncaging_X)]
            self.Aligned_TYX_array = each_lowhigh_instance.makingTYX_from3d_and_2d(uncaging_Z, each_lowhigh_instance.ch)
            self.AlignSmallRegion_2d()  #getting self.shifts_fromSmall = (np aray shift calculated from small region)
            
            flimfile_last = each_lowhigh_instance.latest_path()
            flimarray,_,_ = flim_files_to_nparray([flimfile_last],ch=0,normalize_by_averageNum=True)
            single_plane_YXarray = np.max(flimarray[0],axis=0)
            
            self.analyze_uncaging_point_from_singleplane(single_plane_YXarray)
            self.find_best_point_dend_ori_given(direction, dend_orientation,
                                                uncaging_Y, uncaging_X,ignore_stage_drift=True)
            modified_uncaging_xlist.append(self.uncaging_x)
            modified_uncaging_ylist.append(self.uncaging_y)
            
        self.flim.sendCommand("ClearUncagingLocation")
        sleep(0.5)
        for nth_pos in range(len(modified_uncaging_xlist)):
            self.flim.sendCommand(f"CreateUncagingLocation,{(modified_uncaging_xlist[nth_pos])},{(modified_uncaging_ylist[nth_pos])}")
        thread1.join()
        print("thread1 END")
        self.loop=False
        print("drift_uncaging_process END")
        plt.plot(self.uncaging_each)
        plt.ylabel("Each interval (sec)")
        plt.xlabel("Nth interval")
        plt.show()

        
        
    def start_repeat_short(self,single_plane_align=True,
                           dend_slope_intercept = False):
        self.start=datetime.now()        
        self.folder = self.get_val_sendCommand("State.Files.pathName")
        self.NameStem = self.get_val_sendCommand("State.Files.baseName")
        self.childname = self.NameStem + str(int(self.get_val_sendCommand("State.Files.fileCounter"))).zfill(3)+".flim"
        self.uncaging_each=[]
        thread1 = threading.Thread(target=self.acquire_independent)
        self.stop_acquisition=False
        self.nowGrabbing=True
        self.NthAc = 0
        thread1.start()
        self.loop=True
        
        self.drift_uncaging_process(dend_slope_intercept = dend_slope_intercept)
        thread1.join()
        print("thread1 END")
        self.loop=False
        print("drift_uncaging_process END")
        
        plt.plot(self.uncaging_each)
        plt.ylabel("Each interval (sec)")
        plt.xlabel("Nth interval")
        plt.show()
        
        
    def start_repeat(self, 
                     spine_inipath = False,
                     plot_drift = True,
                     return_failure = False,
                     overwrite_warning_click_yes = False,
                     folder=None,
                     base_name=None,
                     file_counter=None):
        self.start=datetime.now()

        # Optional caller-supplied identity skips three blocking pipe GETs.
        if folder is not None and base_name is not None and file_counter is not None:
            self.folder = folder
            self.NameStem = base_name
            self.childname = (
                f"{base_name}{str(int(file_counter)).zfill(3)}.flim"
            )
        else:
            self.folder = self.get_val_sendCommand("State.Files.pathName")
            self.NameStem = self.get_val_sendCommand("State.Files.baseName")
            self.childname = self.NameStem + str(int(self.get_val_sendCommand("State.Files.fileCounter"))).zfill(3)+".flim"
        self.TxtWind = TextWindow()
        self.showWindow =True
        if self.defined_dendrite == True:
            self.set_spine_dendrite_from_ini(spine_inipath)
        
        for NthAc in range(self.RepeatNum):
            print("\n","= "*20,"\n"*2 ,NthAc+1 ," / ",self.RepeatNum,"\n"*2 , "= "*20 )
            each_acquisition_from=datetime.now()      
            self.TxtWind.udpate("Now Grabbing")
            # self.flim_connect_check()
            # self.flim.sendCommand('StartGrab')  
            # self.wait_while_grabbing()
            success = self.acquisition_include_connect_wait(return_failure=return_failure,
                                                            overwrite_warning_click_yes = overwrite_warning_click_yes)
            if success == False:
                print("Acquisition failed. Reconnecting...")
                if return_failure == True:
                    return False
                else:
                    self.flim.sendCommand('SetCenter')

            if getattr(self, "last_grab_signal_lost", False):
                # No photons (PMT dropout): aligning this file would move the stage
                # or the uncaging point to a wrong place. The caller retries.
                print("Grab has no photon signal; alignment skipped.", flush=True)
                if return_failure:
                    return False
                continue

            self.flimlist=glob.glob(os.path.join(self.folder,f"{self.NameStem}*.flim"))

            need_post_grab_align = (
                self.track_uncaging
                or self.drift_control
                or plot_drift
            )
            if len(self.flimlist)>1 and need_post_grab_align and getattr(self, "check_grab_layout", True):
                # Header-only check: a grab made with other settings (e.g. uncaging
                # timelapse settings on a z-stack) cannot be aligned to the reference.
                grabbed_path = os.path.join(self.folder, self.childname)
                if not os.path.isfile(grabbed_path):
                    grabbed_path = self.flimlist[-1]
                layout_ok, layout_reason = grab_matches_reference(
                    self.flimlist[0], grabbed_path
                )
                if not layout_ok:
                    print(
                        "Grabbed file layout differs from the reference; "
                        f"alignment skipped: {grabbed_path} ({layout_reason})",
                        flush=True,
                    )
                    self.last_grab_layout_error = layout_reason
                    if return_failure:
                        return False
                    continue
            if len(self.flimlist)>1 and need_post_grab_align:
                self.align_two_flimfile()
                self.flim_connect_check()
                if plot_drift == True:
                    self.plot_drift(show=True)

                if self.drift_control==True:
                    # if NthAc < self.RepeatNum-1:
                        if self.drift_cont_galvo==True:
                            self.go_to_relative_pos_galvo(z_move=True)
                        else:
                            self.go_to_relative_pos_motor()
                
                if self.track_uncaging==True:
                    if self.Spine_ZYX==False:
                        print("\n\n\n Spine position is not assigned. Continue.\n\n\n")
                        return
                    self.check_spineZYX_cuboid()
                    self.AlignSmallRegion()
                    self.analyze_uncaging_point()
                    
                    #20230920
                    if self.drift_control==True:
                        # self.shifts_zyx_pixel =
                        self.uncaging_x += self.shifts_zyx_pixel[-1][2]
                        self.uncaging_y += self.shifts_zyx_pixel[-1][1]
                    
                    print(f"Waiting {self.wait_before_sending_unc_pos_sec} seconds before sending uncaging position...")
                    sleep(self.wait_before_sending_unc_pos_sec)
                    self.send_uncaging_pos()
                    
                    if self.ShowUncagingDetection==True:
                        try:
                            if self.defined_dendrite == False:
                                plot_uncaging_point(self.props, self.binarized, self.blur, self.SpinePlaneImg, 
                                                    self.candi_y, self.candi_x, self.cuboid_ZYX)
                            elif self.defined_dendrite == True:
                                plot_uncaging_point_dend_slope_with_original(vector_yx = self.vector_yx, 
                                                                original = self.Small_Aligned_4d_array[0].max(axis=0),
                                                                binary = self.binarized, 
                                                                blur = self.blur, 
                                                                image = self.SpinePlaneImg,
                                                                candi_y = self.candi_y, 
                                                                candi_x = self.candi_x,
                                                                cuboid_ZYX = self.cuboid_ZYX
                                                                )
                        except:
                            print("ERROR on plotting")
            
            if NthAc < self.RepeatNum-1:
                self.wait_until_next(each_acquisition_from)

    def check_spineZYX_cuboid(self):
        for each_dim in [0,1,2]:            
            self.cuboid_ZYX[each_dim] = min(
                        self.Spine_ZYX[each_dim],
                        self.Aligned_4d_array[0].shape[each_dim] - self.Spine_ZYX[each_dim],
                        self.default_cuboid_ZYX[each_dim]
                        )

#%%

if __name__ == "__main__":
    
    singleplane_ini=r"C:\Users\Yasudalab\Documents\FLIMage\Init_Files\Zstep05_128_singleplane.txt"
    # Zstack_ini=r"C:\Users\Yasudalab\Documents\FLIMage\Init_Files\Zstep1_128.txt"
    # Zstack_ini=r"C:\Users\Yasudalab\Documents\FLIMage\Init_Files\Zstep05_128.txt"
    Zstack_ini=r"C:\Users\Yasudalab\Documents\FLIMage\Init_Files\Zstep1_128fast.txt"
    # singleplane_uncaging=r"C:\Users\Yasudalab\Documents\FLIMage\Init_Files\Zsingle_128_uncaging.txt"
    # singleplane_uncaging=r"C:\Users\Yasudalab\Documents\FLIMage\Init_Files\Zsingle_128_uncaging_test.txt"
    inipath_inverted1 = r"C:\Users\Yasudalab\Documents\Tetsuya_GIT\controlFLIMage\DirectionSetting.ini"
    inipath_inverted_lower = r"C:\Users\yasudalab\Documents\Tetsuya_GIT\controlFLIMage\DirectionSetting.ini"
    inipath_laptop = r"C:\Users\WatabeT\Documents\Git\controlFLIMage\DirectionSetting.ini"

    if os.path.exists(inipath_inverted1):
        ini_path = inipath_inverted1
    elif os.path.exists(inipath_inverted_lower):
        ini_path = inipath_inverted_lower
    else:
        ini_path = inipath_laptop
    FLIMageCont = Control_flimage(ini_path = ini_path, debug_mode=True)

    if False:
        FLIMageCont.flim.sendCommand(f'LoadSetting, {Zstack_ini}')
        FLIMageCont.flim.sendCommand(f'SetDIOPanel, 1, 1')
    # FLIMageCont.flim.sendCommand('SetOverwriteWarningOff')
    # FLIMageCont.flim.sendCommand('StartLoop')
    # for i in range(10):
        # res = FLIMageCont.flim.sendCommand("GetRelativeXYZ")
        # print(res)
        # sleep(0.5)
    print("-"*20,"\n","done","\n","-"*20)
    # def get_realtime_value(FLIMageCont):
    #     res = FLIMageCont.flim.sendCommand("GetRealtimeValue")
    #     realtime_value = res.split(", ")[-1]
    #     if realtime_value.isdigit():
    #         return int(realtime_value)
    #     else:
    #         print("realtime_value is not a digit")
    #         return None

    # for i in range(1000):
    #     print(get_realtime_value(FLIMageCont))
    #     sleep(0.1)

    # FLIMageCont.directionMotorZ=-1 #sometimes, it changes. Why?
    
    # FLIMageCont.set_param(RepeatNum=5, interval_sec=30, ch_1or2=2,
    #                       LoadSetting=True,SettingPath=Zstack_ini)
    # FLIMageCont.start_repeat()
    
    # FLIMageCont.define_uncagingPoint()
    
    # # FLIMageCont.Spine_ZYX =[5, 61, 61]
    # # FLIMageCont.Dendrite_ZYX = [0, 56, 65] 

    # FLIMageCont.set_param(RepeatNum=3, interval_sec=30, ch_1or2=2,
    #                       LoadSetting=True,SettingPath=Zstack_ini,
    #                       track_uncaging=True,drift_control=True,
    #                       ShowUncagingDetection=True,drift_cont_galvo=True,expected_grab_duration_sec=22)        
    
    # FLIMageCont.start_repeat()
    
    # FLIMageCont.go_to_uncaging_plane()
    
    # FLIMageCont.set_param(RepeatNum=30, interval_sec=2, ch_1or2=2,
    #                       LoadSetting=True,SettingPath=singleplane_uncaging,
    #                       track_uncaging=True,drift_control=False,drift_cont_galvo=True,
    #                       ShowUncagingDetection=True,DoUncaging=False,expected_grab_duration_sec=1.5)
    # sleep(5)
    
    # FLIMageCont.start_repeat_short()

    # FLIMageCont.back_to_stack_plane()

    # FLIMageCont.set_param(RepeatNum=15, interval_sec=30, ch_1or2=2,
    #                       LoadSetting=True,SettingPath=Zstack_ini,
    #                       track_uncaging=True,drift_control=True,
    #                       ShowUncagingDetection=True,drift_cont_galvo=True,expected_grab_duration_sec=22)    
    
    # FLIMageCont.start_repeat()
    


    
    # plt.imshow(FLIMageCont.Aligned_TYX_array[0])
    # plt.show()
    
    
    # plt.imshow(FLIMageCont.Aligned_TYX_array[1])
    # plt.show()

# each_acquisition_from=datetime.now() 
# for i in range(3):
#     FLIMageCont.flim.sendCommand('IsGrabbing')
#     print(datetime.now() - each_acquisition_from)
# print(i)    
    x,y,z = FLIMageCont.get_position()

    FLIMageCont.go_to_absolute_pos_motor_checkstate(260663.0,211856.0,7247.59)
    # FLIMageCont.go_to_absolute_pos_motor_checkstate(x,y,z+5)
    print("done")
    xyz_text = "260663.0,211856.0,7247.59"
    FLIMageCont.flim.sendCommand(f"SetMotorPosition,{xyz_text}")
    # %%

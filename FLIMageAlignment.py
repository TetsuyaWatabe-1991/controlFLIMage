# -*- coding: utf-8 -*-
"""
Created on Thu Dec  8 19:56:34 2022

@author: yasudalab
"""
import os,glob,math,re
from pathlib import Path
from FLIMageFileReader2 import FileReader
from flim_header_check import grab_shape, shape_mismatch
import matplotlib.pyplot as plt
import numpy as np
from skimage.registration import phase_cross_correlation
from scipy.ndimage import fourier_shift, gaussian_filter, shift as ndimage_shift
from scipy.signal import medfilt
from datetime import datetime
from skimage.transform import resize
from utility.mpl_show import resolve_show

# "traditional": full-FOV frame-0 reference + fourier_shift (default; motor/two-file)
# "highpass": frame-0 reference from highpass XY/YZ spatial correlation
# "roi_adjacent": ROI-local phase correlation + adjacent-frame cumulative
# roi_adjacent can latch onto local features and accumulate runaway shifts.
# Live acquisition scripts pass "highpass" explicitly. These constants stay
# "traditional" so analysis scripts that read them are unchanged.
DEFAULT_ALIGN_METHOD = "traditional"
MOTOR_ALIGN_METHOD = "traditional"
POST_ACQUISITION_ALIGN_METHOD = "traditional"
HIGHPASS_XY_SIGMA = 6.0
# Z is only ~15 slices, so the Z blur is much narrower than the XY blur.
HIGHPASS_YZ_SIGMA_ZY = (1.5, 6.0)
DEFAULT_ROI_HALF_ZYX = (2, 30, 30)  # matches gui_integration.process_small_region

def _series_prefix(one_file_path):
    """Directory plus name up to the counter underscore.

    ``dir/1_pos1_001.flim`` and ``dir/1_pos1_001.tif`` both return
    ``dir/1_pos1_``, which is ``path[:-8]`` for a ``.flim`` file.
    """
    basename = os.path.basename(one_file_path)
    match = re.match(r"(.*_)(\d{3})\.(?:flim|tif|tiff)$", basename, re.IGNORECASE)
    if match is None:
        return one_file_path[:-8]
    directory = os.path.dirname(one_file_path)
    if directory:
        return os.path.join(directory, match.group(1))
    return match.group(1)


def get_flimfile_list(one_file_path):
    prefix = _series_prefix(one_file_path)
    filelist = []
    for extension in ("flim", "tif", "tiff"):
        filelist.extend(glob.glob(prefix + "[0-9][0-9][0-9]." + extension))

    if not isinstance(filelist, list):
        print(f"WARNING: glob.glob returned {type(filelist)}, converting to list")
        filelist = list(filelist) if hasattr(filelist, '__iter__') else []

    def extract_number(filepath):
        basename = os.path.basename(filepath)
        match = re.search(r"_(\d{3})\.(?:flim|tif|tiff)$", basename, re.IGNORECASE)
        if match:
            return int(match.group(1))
        try:
            return int(basename[-8:-5])
        except ValueError:
            return 0
    
    filelist = sorted(filelist, key=extract_number)

    # Deduplicate by normalized path (same key for //server/... and \\server\... on Windows)
    seen = {}
    deduped = []
    for p in filelist:
        key = os.path.normpath(os.path.abspath(p)).lower()
        if key not in seen:
            seen[key] = p
            deduped.append(p)
    filelist = deduped

    return filelist

def CenterPosGet(Tiff_MultiArray,ratio=0.5):
    shape=Tiff_MultiArray.shape
    z_start, z_to = NthDim_Center(shape,1,ratio)
    y_start, y_to = NthDim_Center(shape,2,ratio)
    x_start, x_to = NthDim_Center(shape,3,ratio)
    return z_start, z_to, y_start, y_to, x_start, x_to

def NthDim_Center(shape,NthDim,ratio=0.5):
    NthDimLen=shape[NthDim]
    center=NthDimLen/2
    start=int(center*(1-ratio))
    to=int(center*(1+ratio))
    return start,to

def plot_maxproj(flimpath, ch1or2, savefig=True):
    
    ch = ch1or2 - 1
    Tiff_MultiArray, _, _ = flim_files_to_nparray([flimpath],ch=ch)
    ZYXarray = Tiff_MultiArray[0]
    maxproj = np.max(ZYXarray, axis = 0)
    vmax = np.percentile(maxproj,99.5)

    plt.imshow(maxproj, cmap="gray", vmin = 0, vmax = vmax)    
    plt.axis('off')
    plt.title(flimpath[-8:-5])    
 
    if savefig==True:
        os.makedirs(flimpath[:-8],exist_ok=True)
        savepath = os.path.join(flimpath[:-8],"0.png")
        plt.savefig(savepath, dpi = 72, bbox_inches = 'tight')
    
    plt.show()

def fft_drift_3d(ref_array ,query_array,
                 MedianFilter = False, Ksize = 3):
    if MedianFilter==True:
        ref_array_for_correlation = medfilt(ref_array, kernel_size = Ksize)
        query_array_for_correlation  = medfilt(query_array, kernel_size = Ksize)
    else:
        ref_array_for_correlation = ref_array
        query_array_for_correlation  = query_array
    # shift, error, diffphase = phase_cross_correlation(ref_array, query_array)
    shift, error, diffphase = phase_cross_correlation(ref_array_for_correlation,
                                                      query_array_for_correlation,
                                                      upsample_factor=4)
    img_corr = fourier_shift(np.fft.fftn(query_array), shift)
    aligned_array = np.fft.ifftn(img_corr).real
    return aligned_array, shift


def _apply_shift_array(array, shift, shift_mode="fourier"):
    """Apply sub-pixel shift to a 2D or 3D array."""
    if shift_mode == "fourier":
        img_corr = fourier_shift(np.fft.fftn(array), shift)
        return np.fft.ifftn(img_corr).real
    if shift_mode == "constant":
        return ndimage_shift(array, shift=shift, order=3, mode="constant", cval=0.0)
    raise ValueError(f"Unknown shift_mode: {shift_mode}")


def _estimate_shift_pcc(ref_array, query_array, MedianFilter=False, Ksize=3,
                        upsample_factor=10):
    if MedianFilter:
        ref_for_corr = medfilt(ref_array, kernel_size=Ksize)
        query_for_corr = medfilt(query_array, kernel_size=Ksize)
    else:
        ref_for_corr = ref_array
        query_for_corr = query_array
    shift, error, _ = phase_cross_correlation(
        ref_for_corr, query_for_corr, upsample_factor=upsample_factor
    )
    return shift, error


def _crop_around_center(volume, center_zyx, half_zyx):
    """Crop a ZYX (or YX) volume around center; return cropped volume."""
    cz, cy, cx = center_zyx
    hz, hy, hx = half_zyx
    if volume.ndim == 2:
        y0 = max(0, int(cy) - hy)
        y1 = min(volume.shape[0], int(cy) + hy + 1)
        x0 = max(0, int(cx) - hx)
        x1 = min(volume.shape[1], int(cx) + hx + 1)
        return volume[y0:y1, x0:x1]
    z0 = max(0, int(cz) - hz)
    z1 = min(volume.shape[0], int(cz) + hz + 1)
    y0 = max(0, int(cy) - hy)
    y1 = min(volume.shape[1], int(cy) + hy + 1)
    x0 = max(0, int(cx) - hx)
    x1 = min(volume.shape[2], int(cx) + hx + 1)
    return volume[z0:z1, y0:y1, x0:x1]


def _estimate_z_near_xy(volume_zyx, center_y, center_x, xy_radius=8):
    """Pick Z index with peak intensity near (Y, X)."""
    cy = int(np.clip(round(center_y), 0, volume_zyx.shape[1] - 1))
    cx = int(np.clip(round(center_x), 0, volume_zyx.shape[2] - 1))
    y0 = max(0, cy - xy_radius)
    y1 = min(volume_zyx.shape[1], cy + xy_radius + 1)
    x0 = max(0, cx - xy_radius)
    x1 = min(volume_zyx.shape[2], cx + xy_radius + 1)
    z_profile = volume_zyx[:, y0:y1, x0:x1].max(axis=(1, 2))
    return int(np.argmax(z_profile))


def roi_center_from_iminfo(first_volume, iminfo):
    """
    Build ROI center (Z, Y, X) from uncaging metadata.

    Returns None if uncaging position is unavailable.
    """
    statedict = getattr(iminfo, "statedict", None)
    if not statedict or "State.Uncaging.Position" not in statedict:
        return None
    pos = statedict["State.Uncaging.Position"]
    if pos is None or len(pos) < 2:
        return None
    x_pix = statedict["State.Acq.pixelsPerLine"]
    y_pix = statedict["State.Acq.linesPerFrame"]
    center_x = float(x_pix * pos[0])
    center_y = float(y_pix * pos[1])
    if first_volume.ndim == 3:
        center_z = _estimate_z_near_xy(first_volume, center_y, center_x)
    else:
        center_z = 0
    return (center_z, int(round(center_y)), int(round(center_x)))


def _volume_center(volume):
    if volume.ndim == 2:
        return (0, volume.shape[0] // 2, volume.shape[1] // 2)
    return (volume.shape[0] // 2, volume.shape[1] // 2, volume.shape[2] // 2)


def _resolve_roi_center(first_volume, roi_center_zyx=None, iminfo=None):
    if roi_center_zyx is not None:
        return tuple(roi_center_zyx)
    if iminfo is not None:
        center = roi_center_from_iminfo(first_volume, iminfo)
        if center is not None:
            return center
    return None


def _scale_roi_center_zyx(
    center_zyx: tuple[int, int, int],
    orig_shape_zyx: tuple[int, int, int],
    new_shape_zyx: tuple[int, int, int],
) -> tuple[int, int, int]:
    """Map an ROI center from original ZYX shape to a resized volume."""
    cz, cy, cx = center_zyx
    oz, oy, ox = orig_shape_zyx
    nz, ny, nx = new_shape_zyx
    return (
        int(np.clip(round(cz * nz / max(oz, 1)), 0, max(nz - 1, 0))),
        int(np.clip(round(cy * ny / max(oy, 1)), 0, max(ny - 1, 0))),
        int(np.clip(round(cx * nx / max(ox, 1)), 0, max(nx - 1, 0))),
    )


def _highpass_2d(image, sigma):
    """Subtract a Gaussian blur. Sharp processes remain."""
    source = np.asarray(image, dtype=np.float32)
    return source - gaussian_filter(source, sigma=sigma)


def _spatial_registration_yx(reference, moving):
    """Shift (dy, dx) that registers ``moving`` onto ``reference``.

    Spatial cross-correlation (normalization=None). Phase-only correlation
    returns 0 px on a small crop even when the bright object has moved.
    """
    shift, _error, _diffphase = phase_cross_correlation(
        np.asarray(reference, dtype=np.float32),
        np.asarray(moving, dtype=np.float32),
        upsample_factor=4,
        normalization=None,
    )
    return float(shift[0]), float(shift[1])


def highpass_registration_yx(reference, moving):
    """2D registration shift (dy, dx) of ``moving`` onto ``reference``."""
    dy, dx = _spatial_registration_yx(
        _highpass_2d(reference, HIGHPASS_XY_SIGMA),
        _highpass_2d(moving, HIGHPASS_XY_SIGMA),
    )
    return np.array([dy, dx], dtype=np.float64)


def highpass_registration_zyx(reference, moving):
    """Registration shift (dz, dy, dx) of a ZYX ``moving`` volume onto ``reference``.

    XY is a max projection over Z. YZ is a max projection over X. The Y
    component of the YZ match is discarded.
    """
    dy, dx = _spatial_registration_yx(
        _highpass_2d(np.max(reference, axis=0), HIGHPASS_XY_SIGMA),
        _highpass_2d(np.max(moving, axis=0), HIGHPASS_XY_SIGMA),
    )
    dz, _dy_yz = _spatial_registration_yx(
        _highpass_2d(np.max(reference, axis=2), HIGHPASS_YZ_SIGMA_ZY),
        _highpass_2d(np.max(moving, axis=2), HIGHPASS_YZ_SIGMA_ZY),
    )
    return np.array([dz, dy, dx], dtype=np.float64)


def _align_stack(
    Tiff_MultiArray,
    *,
    method=DEFAULT_ALIGN_METHOD,
    roi_center_zyx=None,
    roi_half_zyx=DEFAULT_ROI_HALF_ZYX,
    iminfo=None,
    MedianFilter=False,
    Ksize=3,
    upsample_factor=10,
    apply_shifts=True,
):
    """
    Align a time-series stack (T, Z, Y, X) or (T, Y, X).

    method:
      - "traditional": frame-0 reference with fourier_shift (default)
      - "highpass": frame-0 reference from highpass XY/YZ spatial correlation
      - "roi_adjacent": adjacent-frame cumulative shifts
    apply_shifts: If False, return the input stack unchanged with computed shifts.
    """
    n_time = Tiff_MultiArray.shape[0]
    first_vol = Tiff_MultiArray[0]
    shifts = np.zeros((n_time, len(first_vol.shape)), dtype=np.float64)

    if method == "traditional":
        for t in range(n_time):
            _, shift = fft_drift_3d(
                first_vol, Tiff_MultiArray[t], MedianFilter, Ksize
            )
            shifts[t] = np.asarray(shift, dtype=np.float64)
        if apply_shifts:
            aligned = np.array([
                _apply_shift_array(Tiff_MultiArray[t], tuple(shifts[t]), "fourier")
                for t in range(n_time)
            ])
        else:
            aligned = Tiff_MultiArray
        return shifts, aligned

    if method == "highpass":
        for t in range(n_time):
            moving = Tiff_MultiArray[t]
            if first_vol.ndim == 2:
                shift = highpass_registration_yx(first_vol, moving)
            else:
                shift = highpass_registration_zyx(first_vol, moving)
            shifts[t] = np.asarray(shift, dtype=np.float64)
        if apply_shifts:
            aligned = np.array([
                _apply_shift_array(Tiff_MultiArray[t], tuple(shifts[t]), "constant")
                for t in range(n_time)
            ])
        else:
            aligned = Tiff_MultiArray
        return shifts, aligned

    if method != "roi_adjacent":
        raise ValueError(
            f"Unknown alignment method: {method}. "
            "Use 'roi_adjacent', 'traditional', or 'highpass'."
        )

    roi_center = _resolve_roi_center(first_vol, roi_center_zyx, iminfo)
    use_roi = roi_center is not None

    for t in range(1, n_time):
        ref_vol = Tiff_MultiArray[t - 1]
        query_vol = Tiff_MultiArray[t]
        if use_roi:
            ref_vol = _crop_around_center(ref_vol, roi_center, roi_half_zyx)
            query_vol = _crop_around_center(query_vol, roi_center, roi_half_zyx)
        delta, _ = _estimate_shift_pcc(
            ref_vol, query_vol,
            MedianFilter=MedianFilter,
            Ksize=Ksize,
            upsample_factor=upsample_factor,
        )
        shifts[t] = shifts[t - 1] + np.asarray(delta, dtype=np.float64)

    if apply_shifts:
        aligned = np.array([
            _apply_shift_array(Tiff_MultiArray[t], tuple(shifts[t]), "constant")
            for t in range(n_time)
        ])
    else:
        aligned = Tiff_MultiArray
    return shifts, aligned


def Align_3d_array(
    Tiff_MultiArray,
    MedianFilter=False,
    Ksize=3,
    method=DEFAULT_ALIGN_METHOD,
    roi_center_zyx=None,
    roi_half_zyx=DEFAULT_ROI_HALF_ZYX,
    iminfo=None,
    upsample_factor=10,
    apply_shifts=True,
):
    return _align_stack(
        Tiff_MultiArray,
        method=method,
        roi_center_zyx=roi_center_zyx,
        roi_half_zyx=roi_half_zyx,
        iminfo=iminfo,
        MedianFilter=MedianFilter,
        Ksize=Ksize,
        upsample_factor=upsample_factor,
        apply_shifts=apply_shifts,
    )


def Align_4d_array(
    Tiff_MultiArray,
    method=DEFAULT_ALIGN_METHOD,
    roi_center_zyx=None,
    roi_half_zyx=DEFAULT_ROI_HALF_ZYX,
    iminfo=None,
    MedianFilter=False,
    Ksize=3,
    upsample_factor=10,
    apply_shifts=True,
):
    return _align_stack(
        Tiff_MultiArray,
        method=method,
        roi_center_zyx=roi_center_zyx,
        roi_half_zyx=roi_half_zyx,
        iminfo=iminfo,
        MedianFilter=MedianFilter,
        Ksize=Ksize,
        upsample_factor=upsample_factor,
        apply_shifts=apply_shifts,
    )

def align_two_flimfile(flim_1, flim_2, ch, return_pixel=False, method=DEFAULT_ALIGN_METHOD):
    if False:
        filelist = [r"G:\ImagingData\Tetsuya\20250511\2ndslice\lowmag2__highmag_6_002.flim",
                    r"G:\ImagingData\Tetsuya\20250511\2ndslice\lowmag2__highmag_6_040.flim"]
        ch = 1#0 is for gfp, 1 is for RFP
    
    filelist = [flim_1, flim_2]
    print("filelist", filelist)
    Tiff_MultiArray, iminfo, relative_sec_list = flim_files_to_nparray(filelist,ch=ch)
    shifts_zyx_pixel, Aligned_4d_array = Align_4d_array(
        Tiff_MultiArray, iminfo=iminfo, method=method
    )
    # print(shifts_zyx_pixel)
    x_um, y_um, z_um = get_xyz_pixel_um(iminfo)
    
    x_relative = x_um*shifts_zyx_pixel[-1][2]
    y_relative = y_um*shifts_zyx_pixel[-1][1]
    z_relative = z_um*shifts_zyx_pixel[-1][0]
    
    if return_pixel == True:
        return [z_relative, y_relative, x_relative], Aligned_4d_array, shifts_zyx_pixel
    else:
        return [z_relative, y_relative, x_relative], Aligned_4d_array


def align_two_flimfile_different_resolution(
    flim_1,
    flim_2,
    ch,
    return_pixel=False,
    debug=False,
    save_img=False,
    show=None,
    method=DEFAULT_ALIGN_METHOD,
):    
    Tiff_MultiArray_1, iminfo_1, _ = flim_files_to_nparray([flim_1],ch=ch)
    Tiff_MultiArray_2, iminfo_2, _ = flim_files_to_nparray([flim_2],ch=ch)
    threeD_array_1 = Tiff_MultiArray_1[0]
    threeD_array_2 = Tiff_MultiArray_2[0]
    lower_x_dim = min(threeD_array_1.shape[2],threeD_array_2.shape[2])
    lower_y_dim = min(threeD_array_1.shape[1],threeD_array_2.shape[1])
    lower_z_dim = min(threeD_array_1.shape[0],threeD_array_2.shape[0])
    
    resized_array1 = resize(
        threeD_array_1, (lower_z_dim, lower_y_dim, lower_x_dim), anti_aliasing=False
    )
    resized_array2 = resize(
        threeD_array_2, (lower_z_dim, lower_y_dim, lower_x_dim), anti_aliasing=False
    )

    resized_shape = (lower_z_dim, lower_y_dim, lower_x_dim)
    roi_center_scaled = None
    raw_center = _resolve_roi_center(threeD_array_1, iminfo=iminfo_1)
    if raw_center is not None:
        roi_center_scaled = _scale_roi_center_zyx(
            raw_center,
            threeD_array_1.shape,
            resized_shape,
        )

    Tiff_MultiArray = np.array([resized_array1, resized_array2])
    shifts_zyx_pixel, Aligned_4d_array = Align_4d_array(
        Tiff_MultiArray,
        method=method,
        iminfo=None,
        roi_center_zyx=roi_center_scaled,
    )
    # print(shifts_zyx_pixel)
    x_um_1, y_um_1, z_um_1 = get_xyz_pixel_um(iminfo_1)
    x_um_2, y_um_2, z_um_2 = get_xyz_pixel_um(iminfo_2)
    x_um = max(x_um_1, x_um_2)
    y_um = max(y_um_1, y_um_2)
    z_um = max(z_um_1, z_um_2)
    
    x_relative = x_um*shifts_zyx_pixel[-1][2]
    y_relative = y_um*shifts_zyx_pixel[-1][1]
    z_relative = z_um*shifts_zyx_pixel[-1][0]
    
    if debug == True or save_img == True:
        print("x_um_1, y_um_1, z_um_1", x_um_1, y_um_1, z_um_1)
        print("x_um_2, y_um_2, z_um_2", x_um_2, y_um_2, z_um_2)
        print("x_um, y_um, z_um", x_um, y_um, z_um)
        print("lower_x_dim, lower_y_dim", lower_x_dim, lower_y_dim)
        print("threeD_array_1.shape, threeD_array_2.shape", threeD_array_1.shape, threeD_array_2.shape)
        vmax = threeD_array_1.max()
        print("ch", ch)
        print("Tiff_MultiArray_1.shape", Tiff_MultiArray_1.shape)
        print("Tiff_MultiArray_2.shape", Tiff_MultiArray_2.shape)
        print("vmax", vmax)
        plt.figure(figsize = (10,10))
        plt.subplot(2,2,1)
        plt.imshow(threeD_array_1[:,:,:].max(axis = 0), cmap = "gray", interpolation="none", vmax = vmax, aspect = "equal",
                   extent=(0, x_um*lower_x_dim, y_um*lower_y_dim, 0))
        plt.title(os.path.basename(flim_1))
        plt.subplot(2,2,2)
        plt.imshow(threeD_array_2[:,:,:].max(axis = 0), cmap = "gray", interpolation="none", vmax = vmax, aspect = "equal",
                   extent=(0, x_um*lower_x_dim, y_um*lower_y_dim, 0))
        plt.title(os.path.basename(flim_2))
        
        plt.subplot(2,2,3)
        plt.imshow(threeD_array_1[:,:,:].max(axis = 1), cmap = "gray", interpolation="none", vmax = vmax, aspect = "equal",
                   extent=(0, x_um*lower_x_dim, z_um*lower_z_dim, 0))
        plt.title(os.path.basename(flim_1))
        plt.subplot(2,2,4)
        plt.imshow(threeD_array_2[:,:,:].max(axis = 1), cmap = "gray", interpolation="none", vmax = vmax, aspect = "equal",
                   extent=(0, x_um*lower_x_dim, z_um*lower_z_dim, 0))
        plt.title(os.path.basename(flim_2))
        if save_img == True:
            dir_name = os.path.join(os.path.dirname(flim_2), "Alignment")
            os.makedirs(dir_name, exist_ok=True)
            save_basename = os.path.splitext(os.path.basename(flim_2))[0]
            plt.savefig(os.path.join(dir_name, save_basename + "_for_align.png"), dpi = 72, bbox_inches = 'tight')
            print(f"Saved alignment image to {os.path.join(dir_name, save_basename + '_for_align.png')}")
        if resolve_show(show):
            plt.show()
        else:
            plt.close()


    if return_pixel == True:
        return [z_relative, y_relative, x_relative], Aligned_4d_array, shifts_zyx_pixel
    else:
        return [z_relative, y_relative, x_relative], Aligned_4d_array



def flim_files_to_nparray(filelist,ch=0,normalize_by_averageNum=True):
    FourDimList=[]
    timestamp_list,relative_sec_list = [],[]
    First=True
    # Header-only layout check before any pixel data is loaded. A file grabbed with
    # other settings (e.g. 11 slices x 80 frames) can need several GiB and used to
    # raise MemoryError here before the shape comparison below could skip it.
    ref_shape = None
    for file_path in filelist:
        if ref_shape is None:
            try:
                ref_shape = grab_shape(file_path)
            except Exception as exc:
                print(file_path, "<- header not readable:", repr(exc))
                ref_shape = None
        else:
            try:
                reason = shape_mismatch(ref_shape, grab_shape(file_path))
            except Exception as exc:
                reason = f"header not readable: {exc!r}"
            if reason is not None:
                print(file_path, '<- skipped read (layout differs from', filelist[0], ':', reason, ')')
                continue
        iminfo = FileReader()
        print(file_path)
        iminfo.read_imageFile(file_path, True) 
        # Get intensity only data
        imagearray=np.array(iminfo.image)
        
        nAveFrame = iminfo.State.Acq.nAveFrame
        if normalize_by_averageNum==False:
            DivBy = 1
        else:
            DivBy = nAveFrame
            
        if First:
            First=False
            imageshape=imagearray.shape


        if imagearray.shape == imageshape:
            intensityarray=(12*np.sum(imagearray,axis=-1))/DivBy
            FourDimList.append(intensityarray)
            timestamp_list.append(datetime.strptime(iminfo.acqTime[0],'%Y-%m-%dT%H:%M:%S.%f'))
            relative_sec_list.append((timestamp_list[-1] - timestamp_list[0]).seconds)
        else:
            print(file_path,'<- skipped read')
            
     
    print("ch",ch)
    Tiff_MultiArray=np.array(FourDimList,dtype=np.uint16)[:,:,0,ch,:,:]
    return Tiff_MultiArray, iminfo, relative_sec_list



def flim_files_to_nparray_uncaging(filelist,
                                  ch=0,
                                  normalize_by_averageNum=True):
    FourDimList=[]
    timestamp_list, relative_sec_list, uncaging_relative_sec_list = [],[],[]
    First=True
    for file_path in filelist:
        iminfo = FileReader()
        print(file_path)
        iminfo.read_imageFile(file_path, True) 
        # Get intensity only data
        imagearray=np.array(iminfo.image)
        
        nAveFrame = iminfo.State.Acq.nAveFrame
        if normalize_by_averageNum==False:
            DivBy = 1
        else:
            DivBy = nAveFrame
            
        if First:
            First=False
            imageshape=imagearray.shape


        if imagearray.shape == imageshape:
            intensityarray=(12*np.sum(imagearray,axis=-1))/DivBy
            FourDimList.append(intensityarray)
            timestamp_list.append(datetime.strptime(iminfo.acqTime[0],'%Y-%m-%dT%H:%M:%S.%f'))
            relative_sec_list.append((timestamp_list[-1] - timestamp_list[0]).seconds)
        else:
            print(imagearray.shape)
            if (imagearray.shape[0] > 29):
                print(file_path,'<- uncaging')
                uncaging_array = ((12*np.sum(imagearray,axis=-1))/DivBy)[:,0,ch,:,:]
                uncaging_iminfo = iminfo
                
                for each_acqtime in iminfo.acqTime:
                    uncaging_relative_sec_list.append(
                        (datetime.strptime(each_acqtime,'%Y-%m-%dT%H:%M:%S.%f') 
                         - timestamp_list[0]).seconds)
            else:
                print(file_path,'<- skipped read')
    print("ch",ch)
    Tiff_MultiArray=np.array(FourDimList,dtype=np.uint16)[:,:,0,ch,:,:]
    
    return Tiff_MultiArray, iminfo, relative_sec_list, uncaging_array, uncaging_iminfo, uncaging_relative_sec_list


def get_xyz_pixel_um(iminfo):
    field_len_x = iminfo.State.Acq.FOV_default[0]
    field_len_y = iminfo.State.Acq.FOV_default[1]
    zoom = iminfo.State.Acq.zoom
    pixels_x = iminfo.State.Acq.pixelsPerLine
    pixels_y = iminfo.State.Acq.linesPerFrame
    x_um = field_len_x/zoom/pixels_x
    y_um = field_len_y/zoom/pixels_y
    z_um = iminfo.State.Acq.sliceStep 
    return x_um, y_um, z_um

def make_save_folders(one_file_path):
    # saveFolder=os.path.join(path.Path(one_file_path).parent,"Analysis",path.Path(one_file_path).stem)
    saveFolder=os.path.join(Path(one_file_path).parent,"Analysis",Path(one_file_path).stem)
    os.makedirs(saveFolder,exist_ok=True)
    EachImgsaveFolder=os.path.join(saveFolder,"EachImg")
    os.makedirs(EachImgsaveFolder,exist_ok=True)
    return saveFolder, EachImgsaveFolder

def plot_alignment_shifts(shifts,iminfo,saveFolder='',savefigure=True,
                          relative_sec_list=False):
    x_um, y_um, z_um = get_xyz_pixel_um(iminfo)

    x_drift = np.array([shifts[i][2] for i in range(0,shifts.shape[0])])*x_um
    y_drift = np.array([shifts[i][1] for i in range(0,shifts.shape[0])])*y_um
    z_drift = np.array([shifts[i][0] for i in range(0,shifts.shape[0])])*z_um
    
    if relative_sec_list==False:
        plt.plot(z_drift, '--g' , label = ' Z drift')
        plt.plot(x_drift, '--m' , label = ' X drfit')
        plt.plot(y_drift, '--k' , label = ' Y drfit')
        plt.ylabel("\u03BCm");plt.xlabel("Time")
    else:
        plt.plot(relative_sec_list, z_drift, '--g' , label = ' Z drift')
        plt.plot(relative_sec_list, x_drift, '--m' , label = ' X drfit')
        plt.plot(relative_sec_list, y_drift, '--k' , label = ' Y drfit')
        plt.ylabel("\u03BCm");plt.xlabel("Time (sec)")
    plt.legend()
    savepath=os.path.join(saveFolder,"XYZdrift.png")
    plt.savefig(savepath,dpi=300,transparent=True,bbox_inches='tight')
    plt.show()
   
    
def single_plane_align_with3dstack_flimfile(StackFilePath,SinglePlaneFilePath,ch=0,
                                            predefined_Z = False, Z_plane = -1):
    # StackFilePath=r"C:\Users\Yasudalab\Documents\Tetsuya_Imaging\20221220\GFPneuron1_20_019.flim"
    # SinglePlaneFilePath=r"C:\Users\Yasudalab\Documents\Tetsuya_Imaging\20221220\GFPneuron1_20_022.flim"  
    print('\n\n ---- \n',StackFilePath,'\n\n',SinglePlaneFilePath)
    Stack_file_list=[StackFilePath]
    SinglePlaneList=[SinglePlaneFilePath]
    ZYX_Stack_array, _ , _ = flim_files_to_nparray(Stack_file_list,ch=ch)
    YX_SinglePlane_array, _ , _ = flim_files_to_nparray(SinglePlaneList,ch=ch)

    if predefined_Z == True:
        print("\n\n  predefined_Z is True;  Using 2d align mode \n\n")
        Tiff_MultiArray = np.array([ZYX_Stack_array[0, Z_plane, :,:] , YX_SinglePlane_array[0,0,:,:]])
        shift, Aligned_TYX_array = Align_3d_array(Tiff_MultiArray, 
                                                  MedianFilter=True,
                                                  Ksize=3)
        single_shift = shift[-1]
    else:
        Z_plane, single_shift, Aligned_TYX_array = single_plane_align_with3dstack(ZYX_Stack_array[0,:,:,:],YX_SinglePlane_array[0,0,:,:])
    
    return Z_plane,single_shift, Aligned_TYX_array



    
# def single_plane_align_with3dstack_flimfile(StackFilePath,SinglePlaneFilePath,ch=1):
#     # StackFilePath=r"C:\Users\Yasudalab\Documents\Tetsuya_Imaging\20221220\GFPneuron1_20_019.flim"
#     # SinglePlaneFilePath=r"C:\Users\Yasudalab\Documents\Tetsuya_Imaging\20221220\GFPneuron1_20_022.flim"  
#     print('\n\n ---- \n',StackFilePath,'\n\n',SinglePlaneFilePath)
#     Stack_file_list=[StackFilePath]
#     SinglePlaneList=[SinglePlaneFilePath]
#     ZYX_Stack_array, _ , _ = flim_files_to_nparray(Stack_file_list,ch=ch)
#     YX_SinglePlane_array, _ , _ = flim_files_to_nparray(SinglePlaneList,ch=ch)
#     Z_plane,single_shift, Aligned_TXY_array = single_plane_align_with3dstack(ZYX_Stack_array[0,:,:,:],YX_SinglePlane_array[0,0,:,:])

#     return Z_plane,single_shift, Aligned_TXY_array
    
    

def mean_square_error(img1,img2,intensity_threshold=5,required_pixel=100):
     if math.prod(img1.shape)!=math.prod(img2.shape):        
         raise TypeError("Given images have different shapes")
         
     # Mask = (img1>intensity_threshold)|(img2>intensity_threshold)
     Mask = (img1>intensity_threshold)
     pixel_size = Mask.sum()
     
     if pixel_size<required_pixel:
         return 987654321
     
     diff= (img1.astype(float)-img2.astype(float))
     err = (Mask*(diff**2)).sum()
     mse = err/(float(pixel_size))
     # print("pixel_size,mse,",pixel_size,mse)
     
     return mse   
   
    
def single_plane_align_with3dstack(ZYX_Stack_array,YX_SinglePlane_array):    
    min_mse= 9876543210
    Z_plane= 9876543210
    for i in range(ZYX_Stack_array.shape[0]):
        ref_img = ZYX_Stack_array[i,:,:]
        moving_img = YX_SinglePlane_array
        shift, error, diffphase = phase_cross_correlation(ref_img, moving_img)
        img_corr = fourier_shift(np.fft.fftn(YX_SinglePlane_array[:,:]), shift)
        aligned_array = np.fft.ifftn(img_corr).real
        
        cut_region=np.abs(shift).astype(int)
        
        for j in range(2):
            if cut_region[j]==0:
                cut_region[j]=-YX_SinglePlane_array.shape[j]
        
        ref_array=ZYX_Stack_array[i,
                                  cut_region[0]:-cut_region[0],
                                  cut_region[1]:-cut_region[1]]
        
        query_array=aligned_array[cut_region[0]:-cut_region[0],
                                  cut_region[1]:-cut_region[1]]
        
        mse = mean_square_error(ref_array,query_array)
        
        if mse < min_mse:
            min_mse=mse
            Z_plane=i
            single_shift=shift
            aligned_array_Z_plane=aligned_array
        
    Aligned_TYX_array=np.array([ZYX_Stack_array[Z_plane,:,:],aligned_array_Z_plane])
    return Z_plane,single_shift, Aligned_TYX_array

#%%

if __name__ == "__main__":
    flim_1 = r"\\RY-LAB-WS04\ImagingData\Tetsuya\20250610\lowmag_002.flim"
    flim_2 = r"\\RY-LAB-WS04\ImagingData\Tetsuya\20250610\lowmag_001.flim"
    ch_1or2 = 2

    for i in range(1,4):
        flim_1 = r"\\RY-LAB-WS04\ImagingData\Tetsuya\20250610\lowmag_001.flim"
        flim_2 = r"\\RY-LAB-WS04\ImagingData\Tetsuya\20250610\lowmag_00" + str(i) + ".flim"
        ch_1or2 = 2
        xyz_relative, Aligned_4d_array, shifts_zyx_pixel = align_two_flimfile_different_resolution(flim_1, flim_2, ch_1or2 - 1, return_pixel = True, debug = True)
        print(xyz_relative)



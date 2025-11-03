import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, butter, filtfilt
import matplotlib.patches as patches

def butter_zero_phase(y, fs, cutoff=5.0, order=4):
    """butterworth for smoothing signal, zero phase."""
    nyq = fs / 2.0
    b, a = butter(order, cutoff / nyq, btype='low')
    return filtfilt(b, a, y)

def robust_minima(x, fs, min_separation_s=0.35, min_width_s=0.08, prominence_frac=0.25):
    """
    Find robust minima for heel strike in x using find_peaks on the inverted signal.
    """
    iqr = np.subtract(*np.nanpercentile(x, [75, 25]))
    prom = max(1e-6, prominence_frac * iqr)
    min_dist = max(3, int(min_separation_s * fs))
    min_width = max(1, int(min_width_s * fs))

    idx, props = find_peaks(-x, distance=min_dist, width=min_width, prominence=prom)
    return idx, props

def robust_maxima(x, fs, min_separation_s=0.35, min_width_s=0.08, prominence_frac=0.25):
    """Maxima for toe off."""
    iqr = np.subtract(*np.nanpercentile(x, [75, 25]))
    prom = max(1e-6, prominence_frac * iqr)
    min_dist = max(3, int(min_separation_s * fs))
    min_width = max(1, int(min_width_s * fs))

    idx, props = find_peaks(x, distance=min_dist, width=min_width, prominence=prom)
    return idx, props


def heel_strike(sacrum, heel, fs, cutoff, timestamps, min_separation=0.35, min_width_s=0.08, prominence_frac=0.25):
    """heel strike == local minima of (sacrum_x - heel_x) IN THE SAGGITAL PLANE. 
    In frontal Plane we move to the z-axis.
    """
    diff_sacrum_heel_raw  = sacrum - heel
    diff_sacrum_heel_filt = butter_zero_phase(diff_sacrum_heel_raw, fs, cutoff=5.0)

    hs_idx, _ = robust_minima(
        diff_sacrum_heel_filt,
        fs=fs,
        min_separation_s=0.35, 
        min_width_s=0.08,
        prominence_frac=0.25    
    )
    heel_strike_times = timestamps[hs_idx]
    heel_strike_values = diff_sacrum_heel_filt[hs_idx]
    print("heel strike times:")
    print(heel_strike_times)

    return heel_strike_times, heel_strike_values, diff_sacrum_heel_raw, diff_sacrum_heel_filt, hs_idx

def toe_off(sacrum, toe, fs, cutoff, timestamps, min_separation=0.35, min_width_s=0.08, prominence_frac=0.25):
    """toeoff is maxima of (sacrum_x - toe_x) in the saggital plane. 
    In frontal place, we move to z-axis
    """
    diff_sacrum_toe_raw  = sacrum - toe
    diff_sacrum_toe_filt = butter_zero_phase(diff_sacrum_toe_raw, fs, cutoff=5.0)

    to_idx, _ = robust_maxima(
        diff_sacrum_toe_filt,
        fs=fs,
        min_separation_s=0.35,
        min_width_s=0.08,
        prominence_frac=0.25
    )
    toe_off_times = timestamps[to_idx]
    toe_off_values = diff_sacrum_toe_filt[to_idx]
    print("toe off times:")
    print(toe_off_times)

    return toe_off_times, toe_off_values, diff_sacrum_toe_raw, diff_sacrum_toe_filt, to_idx

def stance_time(hs_idx, to_idx, timestamps):
    # stance times is heel strike to next toe off time on same leg
    stance_times = []
    hs_ptr = 0
    to_ptr = 0
    while hs_ptr < len(hs_idx) and to_ptr < len(to_idx):
        if to_idx[to_ptr] > hs_idx[hs_ptr]:
            stance_times.append(timestamps[to_idx[to_ptr]] - timestamps[hs_idx[hs_ptr]])
            hs_ptr += 1
            to_ptr += 1
        else:
            to_ptr += 1

    stance_times = np.array(stance_times)
    print("stance times (s):", stance_times)
    if stance_times.size:
        print(f"  mean={stance_times.mean():.3f}, min={stance_times.min():.3f}, max={stance_times.max():.3f}, std={stance_times.std():.3f}")
    return stance_times
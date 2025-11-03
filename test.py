import numpy as np
import matplotlib.pyplot as plt
from monocular_demos.utils import joint_names
from scipy.signal import find_peaks, butter, filtfilt


# Calculate heel strike and toe off times (Saggital)
# Find the average between left and right psis over time to estimate x_sacrum
# Find the (x_heel - x_sacrum) max and (x_toe - x_sacrum) min


def _butterworth_zero_phase(y, fs, cutoff_hz=None, order=4, use_residual_search=True):
    """
    Zero-phase (filtfilt) Butterworth low-pass, as commonly used in biomechanics.
    If cutoff_hz is None and use_residual_search=True, pick cutoff via a simple residual-analysis sweep.
    """
    nyq = fs / 2.0

    def _apply(cut):
        b, a = butter(order, cut / nyq, btype='low', analog=False)
        return filtfilt(b, a, y)

    if cutoff_hz is None and use_residual_search:
        # Simple residual analysis sweep: 1 Hz .. min(0.45*fs, 15 Hz)
        fmax = float(min(0.45 * fs, 15.0))
        candidates = np.linspace(1.0, max(1.5, fmax), num=30)
        residual = []
        for c in candidates:
            yf = _apply(c)
            residual.append(np.sqrt(np.mean((y - yf) ** 2)))
        residual = np.asarray(residual)

        init = residual[0]
        chosen = candidates[np.argmin(residual)]
        for i in range(1, len(candidates)):
            if (residual[i - 1] - residual[i]) < 0.01 * init:
                chosen = candidates[i]
                break
        cutoff_hz = float(chosen)

    if cutoff_hz is None:  # fallback default
        cutoff_hz = float(min(10.0, max(3.0, 0.2 * fs)))

    b, a = butter(order, cutoff_hz / nyq, btype='low', analog=False)
    y_filt = filtfilt(b, a, y)
    return y_filt, cutoff_hz


def stance_time(timestamps, sites):
    """
    Return the stance time of the left and right leg.

    Defined as the time distance between local minimums of the heel in the Y plane.
    This represents the time between heel strikes (stance phase duration).
    """
    # Find heel indices
    lheel_idx = joint_names.index('LHeel')
    rheel_idx = joint_names.index('RHeel')

    # Extract heel Y positions (height)
    left_heel_y = sites[:, lheel_idx, 1]
    right_heel_y = sites[:, rheel_idx, 1]

    # Sampling rate from timestamps (assumes uniform-ish sampling)
    fs = float(1.0 / np.median(np.diff(timestamps)))

    # --- Butterworth zero-phase smoothing ---
    left_heel_y_bw, cutoff_left = _butterworth_zero_phase(left_heel_y, fs)
    right_heel_y_bw, cutoff_right = _butterworth_zero_phase(right_heel_y, fs)

    # A reasonable minimum distance between heel strikes (~0.3 s), tunable
    min_distance_samples = max(5, int(0.3 * fs))

    # --- Heel strikes (local minima) on the Butterworth-smoothed signals ---
    left_minima_indices_bw, _ = find_peaks(-left_heel_y_bw, distance=min_distance_samples)
    right_minima_indices_bw, _ = find_peaks(-right_heel_y_bw, distance=min_distance_samples)

    # Stance times from Butterworth minima
    left_stance_times = np.diff(timestamps[left_minima_indices_bw])
    right_stance_times = np.diff(timestamps[right_minima_indices_bw])

    return (
        np.array(left_stance_times), np.array(right_stance_times),
        left_heel_y, right_heel_y,          # raw (for reference/plotting)
        left_heel_y_bw, right_heel_y_bw,    # butterworth-smoothed
        left_minima_indices_bw, right_minima_indices_bw,
        fs
    )


# === MAIN ===
data = np.load('IMG_5034_fitted_model.npz', allow_pickle=True)
timestamps = data['timestamps']
sites = data['sites']

print('Sites array shape:', sites.shape)
print('Timestamps shape:', timestamps.shape)

# Find indices
lheel_idx = joint_names.index('LHeel')
rheel_idx = joint_names.index('RHeel')
lhip_idx = joint_names.index('LHip')
rhip_idx = joint_names.index('RHip')
lfoot_idx = joint_names.index('LFoot')
rfoot_idx = joint_names.index('RFoot')

ltoe_idx = joint_names.index('LBigToe')
rtoe_idx = joint_names.index('RBigToe')

lpsis_idx = joint_names.index('lpsis')
rpsis_idx = joint_names.index('rpsis')

print("indices:")
print(lheel_idx, rheel_idx, lhip_idx, rhip_idx, lfoot_idx, rfoot_idx, ltoe_idx, rtoe_idx, lpsis_idx, rpsis_idx)

# Extract positions
left_heel_positions = sites[:, lheel_idx, :]
right_heel_positions = sites[:, rheel_idx, :]
left_hip_positions = sites[:, lhip_idx, :]
right_hip_positions = sites[:, rhip_idx, :]
left_foot_positions = sites[:, lfoot_idx, :]
right_foot_positions = sites[:, rfoot_idx, :]
left_toe_positions = sites[:, ltoe_idx, :]
right_toe_positions = sites[:, rtoe_idx, :]
left_psis_positions = sites[:, lpsis_idx, :]
right_psis_positions = sites[:, rpsis_idx, :]




# --------------------------------------------------------
# Original plots (heels, hips, feet in X/Y/Z and top view)
# --------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Heel, Hip, and Foot Positions Over Time')

# X position over time
axes[0, 0].plot(timestamps, left_heel_positions[:, 0], 'b-', label='Left Heel', linewidth=2)
axes[0, 0].plot(timestamps, right_heel_positions[:, 0], 'r-', label='Right Heel', linewidth=2)
axes[0, 0].plot(timestamps, left_hip_positions[:, 0], 'b--', label='Left Hip', linewidth=2, alpha=0.7)
axes[0, 0].plot(timestamps, right_hip_positions[:, 0], 'r--', label='Right Hip', linewidth=2, alpha=0.7)
axes[0, 0].plot(timestamps, left_foot_positions[:, 0], 'b:', label='Left Foot', linewidth=2, alpha=0.8)
axes[0, 0].plot(timestamps, right_foot_positions[:, 0], 'r:', label='Right Foot', linewidth=2, alpha=0.8)
axes[0, 0].set_xlabel('Time (s)')
axes[0, 0].set_ylabel('X Position')
axes[0, 0].set_title('X Position Over Time')
axes[0, 0].legend()
axes[0, 0].grid(True)

# Y position over time (height) with stance times (raw minima markers)
left_heel_y = left_heel_positions[:, 1]
right_heel_y = right_heel_positions[:, 1]
left_minima_indices_raw, _ = find_peaks(-left_heel_y, distance=10)
right_minima_indices_raw, _ = find_peaks(-right_heel_y, distance=10)
left_heel_strikes_raw = timestamps[left_minima_indices_raw]
right_heel_strikes_raw = timestamps[right_minima_indices_raw]

axes[0, 1].plot(timestamps, left_heel_y, 'b-', label='Left Heel', linewidth=2)
axes[0, 1].plot(timestamps, right_heel_y, 'r-', label='Right Heel', linewidth=2)
axes[0, 1].plot(timestamps, left_hip_positions[:, 1], 'b--', label='Left Hip', linewidth=2, alpha=0.7)
axes[0, 1].plot(timestamps, right_hip_positions[:, 1], 'r--', label='Right Hip', linewidth=2, alpha=0.7)
axes[0, 1].plot(timestamps, left_foot_positions[:, 1], 'b:', label='Left Foot', linewidth=2, alpha=0.8)
axes[0, 1].plot(timestamps, right_foot_positions[:, 1], 'r:', label='Right Foot', linewidth=2, alpha=0.8)
axes[0, 1].scatter(left_heel_strikes_raw, left_heel_y[left_minima_indices_raw],
                   color='blue', s=50, marker='v', label='Left Heel Strikes (raw)', zorder=5)
axes[0, 1].scatter(right_heel_strikes_raw, right_heel_y[right_minima_indices_raw],
                   color='red', s=50, marker='v', label='Right Heel Strikes (raw)', zorder=5)
axes[0, 1].set_xlabel('Time (s)')
axes[0, 1].set_ylabel('Y Position (Height)')
axes[0, 1].set_title('Height Over Time with Stance Periods (Raw Minima)')
axes[0, 1].legend()
axes[0, 1].grid(True)

# Z position over time
axes[1, 0].plot(timestamps, left_heel_positions[:, 2], 'b-', label='Left Heel', linewidth=2)
axes[1, 0].plot(timestamps, right_heel_positions[:, 2], 'r-', label='Right Heel', linewidth=2)
axes[1, 0].plot(timestamps, left_hip_positions[:, 2], 'b--', label='Left Hip', linewidth=2, alpha=0.7)
axes[1, 0].plot(timestamps, right_hip_positions[:, 2], 'r--', label='Right Hip', linewidth=2, alpha=0.7)
axes[1, 0].plot(timestamps, left_foot_positions[:, 2], 'b:', label='Left Foot', linewidth=2, alpha=0.8)
axes[1, 0].plot(timestamps, right_foot_positions[:, 2], 'r:', label='Right Foot', linewidth=2, alpha=0.8)
axes[1, 0].set_xlabel('Time (s)')
axes[1, 0].set_ylabel('Z Position (Forward/Backward)')
axes[1, 0].set_title('Forward/Backward Position Over Time')
axes[1, 0].legend()
axes[1, 0].grid(True)

# Top view trajectory
axes[1, 1].plot(left_heel_positions[:, 0], left_heel_positions[:, 1], 'b-', label='Left Heel', linewidth=2)
axes[1, 1].plot(right_heel_positions[:, 0], right_heel_positions[:, 1], 'r-', label='Right Heel', linewidth=2)
axes[1, 1].plot(left_hip_positions[:, 0], left_hip_positions[:, 1], 'b--', label='Left Hip', linewidth=2, alpha=0.7)
axes[1, 1].plot(right_hip_positions[:, 0], right_hip_positions[:, 1], 'r--', label='Right Hip', linewidth=2, alpha=0.7)
axes[1, 1].plot(left_foot_positions[:, 0], left_foot_positions[:, 1], 'b:', label='Left Foot', linewidth=2, alpha=0.8)
axes[1, 1].plot(right_foot_positions[:, 0], right_foot_positions[:, 1], 'r:', label='Right Foot', linewidth=2, alpha=0.8)
axes[1, 1].set_xlabel('X Position')
axes[1, 1].set_ylabel('Y Position')
axes[1, 1].set_title('Heel, Hip, and Foot Trajectory (Top View)')
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.tight_layout()
plt.savefig('heel_hip_positions.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'heel_hip_positions.png'")

# --------------------------------------------------------
# Butterworth zero-phase smoothing + heel strikes (per paper)
# --------------------------------------------------------
(left_stance_times, right_stance_times,
 left_heel_y_raw, right_heel_y_raw,
 left_heel_y_bw, right_heel_y_bw,
 left_minima_indices_bw, right_minima_indices_bw,
 fs) = stance_time(timestamps, sites)

plt.figure(figsize=(14, 6))
plt.plot(timestamps, left_heel_y_raw, 'b--', alpha=0.4, label="Left Heel (raw)")
plt.plot(timestamps, left_heel_y_bw, 'b-', linewidth=2, label="Left Heel (Butterworth zero-phase)")
plt.scatter(timestamps[left_minima_indices_bw], left_heel_y_bw[left_minima_indices_bw],
            color='blue', s=80, marker='v', edgecolors='k', label="Left Heel Strikes (BW)")
plt.plot(timestamps, right_heel_y_raw, 'r--', alpha=0.4, label="Right Heel (raw)")
plt.plot(timestamps, right_heel_y_bw, 'r-', linewidth=2, label="Right Heel (Butterworth zero-phase)")
plt.scatter(timestamps[right_minima_indices_bw], right_heel_y_bw[right_minima_indices_bw],
            color='red', s=80, marker='v', edgecolors='k', label="Right Heel Strikes (BW)")
plt.xlabel("Time (s)")
plt.ylabel("Heel Y Position")
plt.title("Heel Trajectories with Butterworth Zero-Phase Smoothing and Heel Strikes")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('heel_strikes_butter.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'heel_strikes_butter.png'")


(left_stance_times_toe, right_stance_times_toe,
 left_toe_y_raw, right_toe_y_raw,
 left_toe_y_bw, right_toe_y_bw,
 left_minima_indices_bw_toe, right_minima_indices_bw_toe,
 fs_toe) = stance_time(timestamps, sites)

plt.figure(figsize=(14, 6))
plt.plot(timestamps, left_toe_positions[:, 1], 'b--', alpha=0.4, label="Left Toe (raw)")
plt.plot(timestamps, left_toe_positions[:, 1], 'b-', linewidth=2, label="Left Toe (Butterworth zero-phase)")
plt.plot(timestamps, right_toe_positions[:, 1], 'r--', alpha=0.4, label="Right Toe (raw)")
plt.plot(timestamps, right_toe_positions[:, 1], 'r-', linewidth=2, label="Right Toe (Butterworth zero-phase)")
plt.xlabel("Time (s)")
plt.ylabel("Toe Y Position")
plt.title("Toe Trajectories with Butterworth Zero-Phase Smoothing and Toe Strikes")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('toe_strikes_butter.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'toe_strikes_butter.png'")


# Plot the average of left and right psis
plt.figure(figsize=(14, 6))
plt.plot(timestamps, (left_psis_positions[:, 1] + right_psis_positions[:, 1]) / 2, 'b-', linewidth=2, label="Average Psis")
plt.xlabel("Time (s)")
plt.ylabel("Psis Y Position")
plt.title("Average Psis Trajectory")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('psis_average.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'psis_average.png'")




# --------------------------------------------------------
# Stats (based on Butterworth detections)
# --------------------------------------------------------
print(f"\nLeft stance times (Butterworth): {left_stance_times}")
print(f"Right stance times (Butterworth): {right_stance_times}")
if len(left_stance_times) > 0:
    print(f"\nLeft foot stance time statistics:")
    print(f"  Average: {left_stance_times.mean():.3f}s")
    print(f"  Min: {left_stance_times.min():.3f}s")
    print(f"  Max: {left_stance_times.max():.3f}s")
    print(f"  Std: {left_stance_times.std():.3f}s")
if len(right_stance_times) > 0:
    print(f"\nRight foot stance time statistics:")
    print(f"  Average: {right_stance_times.mean():.3f}s")
    print(f"  Min: {right_stance_times.min():.3f}s")
    print(f"  Max: {right_stance_times.max():.3f}s")
    print(f"  Std: {right_stance_times.std():.3f}s")

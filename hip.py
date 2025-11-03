import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, butter, filtfilt
import matplotlib.patches as patches
from kinematic_functions import butter_zero_phase, robust_minima, robust_maxima, toe_off, heel_strike, stance_time



# Pick if the video is from saggital or coronal plane.
saggital = False
coronal = True

# below taken from monocular_demos/utils.py to cut processing times
joint_names = [
    "backneck","upperback","clavicle","sternum","umbilicus","lfronthead","lbackhead","lback","lshom",
    "lupperarm","lelbm","lforearm","lwrithumbside","lwripinkieside","lfin","lasis","lpsis","lfrontthigh",
    "lthigh","lknem","lankm","LHeel","lfifthmetatarsal","LBigToe","lcheek","lbreast","lelbinner","lwaist",
    "lthumb","lfrontinnerthigh","linnerknee","lshin","lfirstmetatarsal","lfourthtoe","lscapula","lbum",
    "rfronthead","rbackhead","rback","rshom","rupperarm","relbm","rforearm","rwrithumbside","rwripinkieside",
    "rfin","rasis","rpsis","rfrontthigh","rthigh","rknem","rankm","RHeel","rfifthmetatarsal","RBigToe",
    "rcheek","rbreast","relbinner","rwaist","rthumb","rfrontinnerthigh","rinnerknee","rshin","rfirstmetatarsal",
    "rfourthtoe","rscapula","rbum","Head","mhip","CHip","Neck","LAnkle","LElbow","LHip","LHand","LKnee",
    "LShoulder","LWrist","LFoot","RAnkle","RElbow","RHip","RHand","RKnee","RShoulder","RWrist","RFoot",
]

data = np.load('IMG_5027_fitted_model.npz', allow_pickle=True)
timestamps = data['timestamps']
sites = data['sites']

print('Sites array shape:', sites.shape)
print('Timestamps shape:', timestamps.shape)

# sampling rate and cutoff
fs = 1.0 / np.median(np.diff(timestamps))
cutoff = 0.5

# Find indices
lhip_idx = joint_names.index('LHip')
rhip_idx = joint_names.index('RHip')

lpsis_idx = joint_names.index('lpsis')
rpsis_idx = joint_names.index('rpsis')

lasis_idx = joint_names.index('lasis')
rasis_idx = joint_names.index('rasis')

# Extract positions
left_hip_positions   = sites[:, lhip_idx, :]
right_hip_positions  = sites[:, rhip_idx, :]

left_psis_positions  = sites[:, lpsis_idx, :]
right_psis_positions = sites[:, rpsis_idx, :]

left_asis_positions = sites[:, lasis_idx, :]
right_asis_positions = sites[:, rasis_idx, :]

if saggital:
    left_hip_x = left_hip_positions[:, 1]
    right_hip_x = right_hip_positions[:, 1]
    left_asis_x = left_asis_positions[:, 1]
    right_asis_x = right_asis_positions[:, 1]
    left_psis_x = left_psis_positions[:, 1]
    right_psis_x = right_psis_positions[:, 1]
    
elif coronal:
    left_hip_x = left_hip_positions[:, 1]
    right_hip_x = right_hip_positions[:, 1]
    left_asis_x = left_asis_positions[:, 1]
    right_asis_x = right_asis_positions[:, 1]
    left_psis_x = left_psis_positions[:, 1]
    right_psis_x = right_psis_positions[:, 1]
else:
    raise ValueError("Invalid plane selected")






# --- 1) Build a pelvis segment & compute pelvic obliquity (frontal plane angle) ---
# Pelvis origin ~ midpoint of ASISs; define ASIS line vector in the coronal view.
pelvis_origin = 0.5 * (left_asis_positions + right_asis_positions)

# Use ASIS line components. Assuming Y is vertical (up) and X is left-right in your data:
dx = right_asis_positions[:, 0] - left_asis_positions[:, 0]   # horizontal separation (left-right)
dy = right_asis_positions[:, 1] - left_asis_positions[:, 1]   # vertical difference (up-down)

# Pelvic obliquity angle: angle between ASIS line and horizontal (in degrees).
# Positive if right ASIS is higher than left; negative if right side dropped.
pelvic_obliquity_deg_raw = np.degrees(np.arctan2(dy, dx))

# --- 2) Smooth with zero-phase Butterworth (standard in gait) ---
pelvic_obliquity_deg = butter_zero_phase(pelvic_obliquity_deg_raw, fs=fs, cutoff=5.0)  # try 4–6 Hz

# --- 3) Get stance windows per leg (you already import heel_strike/toe_off/stance_time) ---
# Build sacrum estimate (PSIS midpoint), then use heel/toe X for events (sagittal) or Z if needed (coronal).
sacrum = 0.5 * (left_psis_positions[:, 0] + right_psis_positions[:, 0])  # X component
# If you prefer coronal view events, swap to Z components for sacrum/foot/toe.

# You’ll need heel/toe X series for events (add these indices if not present):
lheel_idx = joint_names.index('LHeel');  rheel_idx = joint_names.index('RHeel')
ltoe_idx  = joint_names.index('LBigToe'); rtoe_idx  = joint_names.index('RBigToe')

left_heel_x  = sites[:, lheel_idx,  0]
right_heel_x = sites[:, rheel_idx, 0]
left_toe_x   = sites[:, ltoe_idx,   0]
right_toe_x  = sites[:, rtoe_idx,  0]

# Detect events (uses your butter & robust peak settings internally if you wired them as before):
lhs_times, _, _, _, lhs_idx = heel_strike(sacrum, left_heel_x, fs, cutoff, timestamps)
lto_times, _,  _, _,  lto_idx = toe_off(sacrum, left_toe_x, fs, cutoff, timestamps)
rhs_times, _, _, _, rhs_idx = heel_strike(sacrum, right_heel_x, fs, cutoff, timestamps)
rto_times, _,  _, _,  rto_idx = toe_off(sacrum, right_toe_x, fs, cutoff, timestamps)

# stance windows (HS→TO for same leg)
l_stance_times = stance_time(lhs_idx, lto_idx, timestamps)  # (durations for info)
r_stance_times = stance_time(rhs_idx, rto_idx, timestamps)

# --- 4) Quantify “hip drop” per stance as negative pelvic obliquity excursion on the swing (contralateral) side ---
# When LEFT leg is in stance, the RIGHT hemipelvis may drop → negative values (right lower than left).
# For each LEFT stance (HS_left[k] → TO_left[k]), take the minimum of pelvic_obliquity_deg (more negative = more drop).
def stance_minima(obliquity_deg, start_idx_list, end_idx_list):
    mins = []
    # Pair each HS with the next TO:
    to_ptr = 0
    for h in start_idx_list:
        while to_ptr < len(end_idx_list) and end_idx_list[to_ptr] <= h:
            to_ptr += 1
        if to_ptr >= len(end_idx_list):
            break
        i0, i1 = h, end_idx_list[to_ptr]
        mins.append(np.nanmin(obliquity_deg[i0:i1+1]))
        to_ptr += 1
    return np.array(mins)

left_stance_drop_deg  = stance_minima(pelvic_obliquity_deg, lhs_idx, lto_idx)   # expected ≤ 0 (right side drop)
right_stance_drop_deg = stance_minima(pelvic_obliquity_deg, rhs_idx, rto_idx)   # expected ≥ 0 if left side drops; use -min if you want magnitude

# (Optional) Convert to magnitudes for easier comparison:
left_stance_drop_mag  = -left_stance_drop_deg  # more positive = bigger contralateral drop during LEFT stance
right_stance_drop_mag =  right_stance_drop_deg # if your sign is opposite, take abs()

print("Left stance hip-drop (deg, magnitude):", np.round(left_stance_drop_mag, 2),
      "mean:", np.nanmean(left_stance_drop_mag).round(2))
print("Right stance hip-drop (deg, magnitude):", np.round(right_stance_drop_mag, 2),
      "mean:", np.nanmean(right_stance_drop_mag).round(2))


# --- 5) Visualization: Pelvic Obliquity with Hip Drop Annotations ---
def add_hip_drop_arrows(ax, hs_idx, to_idx, timestamps, hip_drop_magnitudes, color='red', alpha=0.6, y_offset=0.9):
    """
    Add arrow-width lines showing hip drop magnitude during stance phases.
    
    Args:
        ax: matplotlib axis
        hs_idx: heel strike indices
        to_idx: toe off indices  
        timestamps: time array
        hip_drop_magnitudes: array of hip drop magnitudes (in degrees)
        color: color of the arrows
        alpha: transparency
        y_offset: vertical offset for the arrows (relative to y-axis range)
    """
    # Get the y-axis limits for positioning arrows
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    arrow_y = y_min + y_offset * y_range
    
    # Create arrows for each stance period
    hs_ptr = 0
    to_ptr = 0
    arrow_idx = 0
    
    while hs_ptr < len(hs_idx) and to_ptr < len(to_idx) and arrow_idx < len(hip_drop_magnitudes):
        if to_idx[to_ptr] > hs_idx[hs_ptr]:
            # Calculate start and end times
            start_time = timestamps[hs_idx[hs_ptr]]
            end_time = timestamps[to_idx[to_ptr]]
            
            # Create arrow
            arrow = patches.FancyArrowPatch(
                (start_time, arrow_y), (end_time, arrow_y),
                arrowstyle='<->', mutation_scale=20, 
                color=color, alpha=alpha, linewidth=3,
                zorder=4
            )
            ax.add_patch(arrow)
            
            # Add hip drop magnitude text above the arrow
            mid_time = (start_time + end_time) / 2
            ax.text(mid_time, arrow_y + 0.02 * y_range, f'{hip_drop_magnitudes[arrow_idx]:.2f}°',
                   ha='center', va='bottom', fontsize=8, color=color, 
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
            
            hs_ptr += 1
            to_ptr += 1
            arrow_idx += 1
        else:
            to_ptr += 1


# Create comprehensive hip drop visualization
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))

# Plot 1: Pelvic Obliquity over time with LEFT stance hip drops
ax1.plot(timestamps, pelvic_obliquity_deg_raw, 'gray', alpha=0.3, linewidth=1, label='Pelvic Obliquity (raw)')
ax1.plot(timestamps, pelvic_obliquity_deg, 'b-', linewidth=2.5, label='Pelvic Obliquity (filtered)')
ax1.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5, label='Level (0°)')

# Mark heel strikes and toe offs for left leg
ax1.scatter(lhs_times, pelvic_obliquity_deg[lhs_idx], color='red', s=80, marker='v', 
           label='Left Heel Strike', zorder=5, edgecolors='darkred', linewidths=1.5)
ax1.scatter(lto_times, pelvic_obliquity_deg[lto_idx], color='darkred', s=80, marker='^', 
           label='Left Toe Off', zorder=5, edgecolors='red', linewidths=1.5)

# Add hip drop arrows for LEFT stance (contralateral hip drop)
add_hip_drop_arrows(ax1, lhs_idx, lto_idx, timestamps, left_stance_drop_mag, 
                    color='red', alpha=0.7, y_offset=0.88)

ax1.set_xlabel('Time (s)', fontsize=12)
ax1.set_ylabel('Pelvic Obliquity (degrees)', fontsize=12)
ax1.set_title('Left Stance Phase: Hip Drop Analysis\n(Positive = Right side higher, Negative = Left side higher)', 
              fontsize=14, fontweight='bold')
ax1.legend(loc='upper right', fontsize=10)
ax1.grid(True, alpha=0.3)

# Plot 2: Pelvic Obliquity over time with RIGHT stance hip drops
ax2.plot(timestamps, pelvic_obliquity_deg_raw, 'gray', alpha=0.3, linewidth=1, label='Pelvic Obliquity (raw)')
ax2.plot(timestamps, pelvic_obliquity_deg, 'b-', linewidth=2.5, label='Pelvic Obliquity (filtered)')
ax2.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5, label='Level (0°)')

# Mark heel strikes and toe offs for right leg
ax2.scatter(rhs_times, pelvic_obliquity_deg[rhs_idx], color='blue', s=80, marker='v', 
           label='Right Heel Strike', zorder=5, edgecolors='darkblue', linewidths=1.5)
ax2.scatter(rto_times, pelvic_obliquity_deg[rto_idx], color='darkblue', s=80, marker='^', 
           label='Right Toe Off', zorder=5, edgecolors='blue', linewidths=1.5)

# Add hip drop arrows for RIGHT stance (contralateral hip drop)
add_hip_drop_arrows(ax2, rhs_idx, rto_idx, timestamps, right_stance_drop_mag, 
                    color='blue', alpha=0.7, y_offset=0.88)

ax2.set_xlabel('Time (s)', fontsize=12)
ax2.set_ylabel('Pelvic Obliquity (degrees)', fontsize=12)
ax2.set_title('Right Stance Phase: Hip Drop Analysis\n(Positive = Right side higher, Negative = Left side higher)', 
              fontsize=14, fontweight='bold')
ax2.legend(loc='upper right', fontsize=10)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('hip_drop_analysis.png', dpi=300, bbox_inches='tight')
print("Hip drop visualization saved as 'hip_drop_analysis.png'")


# Create a combined overlay plot similar to stance time visualization
fig, ax = plt.subplots(figsize=(16, 8))

# Plot pelvic obliquity
ax.plot(timestamps, pelvic_obliquity_deg_raw, 'gray', alpha=0.3, linewidth=1, label='Pelvic Obliquity (raw)')
ax.plot(timestamps, pelvic_obliquity_deg, 'b-', linewidth=2.5, label='Pelvic Obliquity (filtered)')
ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5, label='Level (0°)')

# Mark all gait events
ax.scatter(lhs_times, pelvic_obliquity_deg[lhs_idx], color='red', s=80, marker='v', 
           label='Left Heel Strike', zorder=5, edgecolors='darkred', linewidths=1.5)
ax.scatter(lto_times, pelvic_obliquity_deg[lto_idx], color='darkred', s=60, marker='^', 
           label='Left Toe Off', zorder=5, edgecolors='red', linewidths=1.5)
ax.scatter(rhs_times, pelvic_obliquity_deg[rhs_idx], color='blue', s=80, marker='v', 
           label='Right Heel Strike', zorder=5, edgecolors='darkblue', linewidths=1.5)
ax.scatter(rto_times, pelvic_obliquity_deg[rto_idx], color='darkblue', s=60, marker='^', 
           label='Right Toe Off', zorder=5, edgecolors='blue', linewidths=1.5)

# Add hip drop arrows for both legs
add_hip_drop_arrows(ax, lhs_idx, lto_idx, timestamps, left_stance_drop_mag, 
                    color='red', alpha=0.7, y_offset=0.92)
add_hip_drop_arrows(ax, rhs_idx, rto_idx, timestamps, right_stance_drop_mag, 
                    color='blue', alpha=0.7, y_offset=0.82)

# Add text annotation with mean values
textstr = f'Mean Left Stance Hip Drop: {np.nanmean(left_stance_drop_mag):.2f}°\nMean Right Stance Hip Drop: {np.nanmean(right_stance_drop_mag):.2f}°'
props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=12,
        verticalalignment='top', bbox=props)

ax.set_xlabel('Time (s)', fontsize=12)
ax.set_ylabel('Pelvic Obliquity (degrees)', fontsize=12)
ax.set_title('Combined Hip Drop Analysis: Both Legs\n(Hip drop magnitude shown during stance phases)', 
             fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=9, ncol=2)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('combined_hip_drop_overlay.png', dpi=300, bbox_inches='tight')
print("Combined hip drop visualization saved as 'combined_hip_drop_overlay.png'")

plt.show()

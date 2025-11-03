import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, butter, filtfilt
import matplotlib.patches as patches
from kinematic_functions import butter_zero_phase, robust_minima, robust_maxima, toe_off, heel_strike, stance_time

def add_stance_duration_arrows(ax, hs_idx, to_idx, timestamps, stance_times, color='red', alpha=0.6, y_offset=0):
    """
    Add arrow-width lines showing stance duration on the plot.
    
    Args:
        ax: matplotlib axis
        hs_idx: heel strike indices
        to_idx: toe off indices  
        timestamps: time array
        stance_times: array of stance durations
        color: color of the arrows
        alpha: transparency
        y_offset: vertical offset for the arrows
    """
    # Get the y-axis limits for positioning arrows
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    arrow_y = y_min + y_offset * y_range
    
    # Create arrows for each stance period
    hs_ptr = 0
    to_ptr = 0
    arrow_idx = 0
    
    while hs_ptr < len(hs_idx) and to_ptr < len(to_idx) and arrow_idx < len(stance_times):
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
            
            # Add duration text above the arrow
            mid_time = (start_time + end_time) / 2
            ax.text(mid_time, arrow_y + 0.02 * y_range, f'{stance_times[arrow_idx]:.2f}s',
                   ha='center', va='bottom', fontsize=8, color=color, 
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
            
            hs_ptr += 1
            to_ptr += 1
            arrow_idx += 1
        else:
            to_ptr += 1

# function for getting stance time
# 'IMG_5034_fitted_model.npz', example data path
# Plane is either saggital or coronal
def get_stance_time(plane, data_path):

    """ data_path is the fitted_model.npz file produced from the biomechanical model
    
    plane look sat either saggital or coronal to estimate stand time per leg. Returns stance times of the left and right leg"""

    # Pick if the video is from saggital or coronal plane.
    if plane == 'saggital':
        saggital = True
        coronal = False
    elif plane == 'coronal':
        saggital = False
        coronal = True
    else:
        raise ValueError("Invalid plane selected")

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

    data = np.load(data_path, allow_pickle=True)
    timestamps = data['timestamps']
    sites = data['sites']
    # verify this more ^
    print('Sites array shape:', sites.shape)
    print('Timestamps shape:', timestamps.shape)

    # sampling rate and cutoff
    fs = 1.0 / np.median(np.diff(timestamps))
    cutoff = 0.5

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
    left_heel_positions  = sites[:, lheel_idx, :]
    right_heel_positions = sites[:, rheel_idx, :]
    left_hip_positions   = sites[:, lhip_idx, :]
    right_hip_positions  = sites[:, rhip_idx, :]
    left_foot_positions  = sites[:, lfoot_idx, :]
    right_foot_positions = sites[:, rfoot_idx, :]
    left_toe_positions   = sites[:, ltoe_idx, :]
    right_toe_positions  = sites[:, rtoe_idx, :]
    left_psis_positions  = sites[:, lpsis_idx, :]
    right_psis_positions = sites[:, rpsis_idx, :]

    # sacrum estimation given psis locations
    sacrum_positions = (left_psis_positions + right_psis_positions) / 2.0

    if saggital:
        sacrum_x = sacrum_positions[:, 0]
        left_heel_x = left_heel_positions[:, 0]
        left_toe_x  = left_toe_positions[:, 0]
        right_heel_x = right_heel_positions[:, 0]
        right_toe_x = right_toe_positions[:, 0]
    elif coronal:
        sacrum_x = sacrum_positions[:, 2]
        left_heel_x = left_heel_positions[:, 2]
        left_toe_x  = left_toe_positions[:, 2]
        right_heel_x = right_heel_positions[:, 2]
        right_toe_x = right_toe_positions[:, 2]
    else:
        raise ValueError("Invalid plane selected")


    # LEFT LEG

    # left leg heel strike == local minima of (sacrum_x - left_heel_x)
    lheel_strike_times, lheel_strike_values, diff_sacrum_lheel_x_raw, diff_sacrum_lheel_x_filt, lhs_idx = heel_strike(sacrum_x, left_heel_x, fs, cutoff, timestamps)

    # toeoff on left leg maxima of (sacrum_x - left_toe_x)
    ltoe_off_times, ltoe_off_values, diff_sacrum_ltoe_x_raw, diff_sacrum_ltoe_x_filt, lto_idx = toe_off(sacrum_x, left_toe_x, fs, cutoff, timestamps)

    # stance times is heel strike to next toe off time on same leg
    lstance_times = stance_time(lhs_idx, lto_idx, timestamps)
    print(lstance_times)

    # RIGHT LEG

    # Right leg heel strike == local minima of (sacrum_x - right_heel_x)
    rheel_strike_times, rheel_strike_values, diff_sacrum_rheel_x_raw, diff_sacrum_rheel_x_filt, rhs_idx = heel_strike(sacrum_x, right_heel_x, fs, cutoff, timestamps)

    # toeoff on right leg maxima of (sacrum_x - right_toe_x)
    rtoe_off_times, rtoe_off_values, diff_sacrum_rtoe_x_raw, diff_sacrum_rtoe_x_filt, rto_idx = toe_off(sacrum_x, right_toe_x, fs, cutoff, timestamps)

    # stance times is heel strike to next toe off time on same leg
    rstance_times = stance_time(rhs_idx, rto_idx, timestamps)
    print(rstance_times)
    
    return {
        'timestamps': timestamps,
        'sites': sites,
        'lstance_times': lstance_times,
        'rstance_times': rstance_times,
        'lhs_idx': lhs_idx,
        'rhs_idx': rhs_idx,
        'lto_idx': lto_idx,
        'rto_idx': rto_idx,
        'lheel_strike_values': lheel_strike_values,
        'ltoe_off_values': ltoe_off_values,
        'rheel_strike_values': rheel_strike_values,
        'rtoe_off_values': rtoe_off_values,
        'diff_sacrum_lheel_x_raw': diff_sacrum_lheel_x_raw,
        'diff_sacrum_lheel_x_filt': diff_sacrum_lheel_x_filt,
        'diff_sacrum_ltoe_x_raw': diff_sacrum_ltoe_x_raw,
        'diff_sacrum_ltoe_x_filt': diff_sacrum_ltoe_x_filt,
        'diff_sacrum_rheel_x_raw': diff_sacrum_rheel_x_raw,
        'diff_sacrum_rheel_x_filt': diff_sacrum_rheel_x_filt,
        'diff_sacrum_rtoe_x_raw': diff_sacrum_rtoe_x_raw,
        'diff_sacrum_rtoe_x_filt': diff_sacrum_rtoe_x_filt,
        'sacrum_x': sacrum_x,
        'left_heel_x': left_heel_x,
        'left_toe_x': left_toe_x,
        'right_heel_x': right_heel_x,
        'right_toe_x': right_toe_x
    }

if __name__ == "__main__":
    # Run the function on the example data
    results = get_stance_time('saggital', 'parkinsons_fitted_model.npz')
    
    # Unpack the results
    timestamps = results['timestamps']
    sites = results['sites']
    lstance_times = results['lstance_times']
    rstance_times = results['rstance_times']
    lhs_idx = results['lhs_idx']
    rhs_idx = results['rhs_idx']
    lto_idx = results['lto_idx']
    rto_idx = results['rto_idx']
    lheel_strike_values = results['lheel_strike_values']
    ltoe_off_values = results['ltoe_off_values']
    rheel_strike_values = results['rheel_strike_values']
    rtoe_off_values = results['rtoe_off_values']
    diff_sacrum_lheel_x_raw = results['diff_sacrum_lheel_x_raw']
    diff_sacrum_lheel_x_filt = results['diff_sacrum_lheel_x_filt']
    diff_sacrum_ltoe_x_raw = results['diff_sacrum_ltoe_x_raw']
    diff_sacrum_ltoe_x_filt = results['diff_sacrum_ltoe_x_filt']
    diff_sacrum_rheel_x_raw = results['diff_sacrum_rheel_x_raw']
    diff_sacrum_rheel_x_filt = results['diff_sacrum_rheel_x_filt']
    diff_sacrum_rtoe_x_raw = results['diff_sacrum_rtoe_x_raw']
    diff_sacrum_rtoe_x_filt = results['diff_sacrum_rtoe_x_filt']
    sacrum_x = results['sacrum_x']
    left_heel_x = results['left_heel_x']
    left_toe_x = results['left_toe_x']
    right_heel_x = results['right_heel_x']
    right_toe_x = results['right_toe_x']
    
    ############# PLOTS FOR PROOF #############
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(timestamps, diff_sacrum_lheel_x_raw,  'b--', alpha=0.5, linewidth=1.5, label="Sacrum - Left Heel X (raw)")
    ax.plot(timestamps, diff_sacrum_lheel_x_filt, 'b-',  linewidth=2.0, label="Sacrum - Left Heel X (filtered)")
    ax.plot(timestamps, left_heel_x, 'r--', linewidth=2, label="Left Heel X")
    ax.plot(timestamps, sacrum_x,    'g--', linewidth=2, label="Sacrum X")
    ax.scatter(timestamps[lhs_idx], lheel_strike_values, color='black', s=50, marker='o',
                label="Heel Strikes (robust minima)", zorder=5)

    # Add stance duration arrows
    add_stance_duration_arrows(ax, lhs_idx, lto_idx, timestamps, lstance_times, 
                              color='red', alpha=0.7, y_offset=0.1)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("X Position")
    ax.set_title("Sacrum - Left Heel X Position (robust minima) with Stance Duration")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig('diff_sacrum_lheel_x.png', dpi=300, bbox_inches='tight')
    print("Plot saved as 'diff_sacrum_lheel_x.png'")


    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(timestamps, diff_sacrum_ltoe_x_raw,  'b--', alpha=0.5, linewidth=1.5, label="Sacrum - Left Toe X (raw)")
    ax.plot(timestamps, diff_sacrum_ltoe_x_filt, 'b-',  linewidth=2.0, label="Sacrum - Left Toe X (filtered)")
    ax.plot(timestamps, left_toe_x, 'r--', linewidth=2, label="Left Toe X")
    ax.plot(timestamps, sacrum_x,   'g--', linewidth=2, label="Sacrum X")
    ax.scatter(timestamps[lto_idx], ltoe_off_values, color='black', s=50, marker='o',
                label="Toe Offs (robust maxima)", zorder=5)

    # Add stance duration arrows
    add_stance_duration_arrows(ax, lhs_idx, lto_idx, timestamps, lstance_times, 
                              color='red', alpha=0.7, y_offset=0.1)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("X Position")
    ax.set_title("Sacrum - Left Toe X Position (robust maxima) with Stance Duration")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig('diff_sacrum_ltoe_x.png', dpi=300, bbox_inches='tight')
    print("Plot saved as 'diff_sacrum_ltoe_x.png'")

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(timestamps, diff_sacrum_rheel_x_raw,  'b--', alpha=0.5, linewidth=1.5, label="Sacrum - Right Heel X (raw)")
    ax.plot(timestamps, diff_sacrum_rheel_x_filt, 'b-',  linewidth=2.0, label="Sacrum - Right Heel X (filtered)")
    ax.plot(timestamps, right_heel_x, 'r--', linewidth=2, label="Right Heel X")
    ax.plot(timestamps, sacrum_x,    'g--', linewidth=2, label="Sacrum X")
    ax.scatter(timestamps[rhs_idx], rheel_strike_values, color='black', s=50, marker='o',
                label="Heel Strikes (robust minima)", zorder=5)

    # Add stance duration arrows
    add_stance_duration_arrows(ax, rhs_idx, rto_idx, timestamps, rstance_times, 
                              color='blue', alpha=0.7, y_offset=0.1)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("X Position")
    ax.set_title("Sacrum - Right Heel X Position (robust minima) with Stance Duration")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig('diff_sacrum_rheel_x.png', dpi=300, bbox_inches='tight')
    print("Plot saved as 'diff_sacrum_rheel_x.png'")

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(timestamps, diff_sacrum_rtoe_x_raw,  'b--', alpha=0.5, linewidth=1.5, label="Sacrum - Right Toe X (raw)")
    ax.plot(timestamps, diff_sacrum_rtoe_x_filt, 'b-',  linewidth=2.0, label="Sacrum - Right Toe X (filtered)")
    ax.plot(timestamps, right_toe_x, 'r--', linewidth=2, label="Right Toe X")
    ax.plot(timestamps, sacrum_x,   'g--', linewidth=2, label="Sacrum X")
    ax.scatter(timestamps[rto_idx], rtoe_off_values, color='black', s=50, marker='o',
                label="Toe Offs (robust maxima)", zorder=5)

    # Add stance duration arrows
    add_stance_duration_arrows(ax, rhs_idx, rto_idx, timestamps, rstance_times, 
                              color='blue', alpha=0.7, y_offset=0.1)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("X Position")
    ax.set_title("Sacrum - Right Toe X Position (robust maxima) with Stance Duration")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig('diff_sacrum_rtoe_x.png', dpi=300, bbox_inches='tight')
    print("Plot saved as 'diff_sacrum_rtoe_x.png'")

    ############# COMBINED STANCE DURATION OVERLAY #############
    print("\nCreating combined stance duration overlay...")

    fig, ax = plt.subplots(figsize=(16, 8))

    # Plot the raw heel and toe positions
    ax.plot(timestamps, left_heel_x, 'b-', linewidth=2.0, label="Left Heel X", alpha=0.8)
    ax.plot(timestamps, right_heel_x, 'r-', linewidth=2.0, label="Right Heel X", alpha=0.8)
    ax.plot(timestamps, left_toe_x, 'b--', linewidth=2.0, label="Left Toe X", alpha=0.8)
    ax.plot(timestamps, right_toe_x, 'r--', linewidth=2.0, label="Right Toe X", alpha=0.8)

    # Add heel strikes for both legs (using raw heel positions)
    ax.scatter(timestamps[lhs_idx], left_heel_x[lhs_idx], color='blue', s=60, marker='v',
                label="Left Heel Strikes", zorder=6, edgecolors='black', linewidth=1)
    ax.scatter(timestamps[rhs_idx], right_heel_x[rhs_idx], color='red', s=60, marker='v',
                label="Right Heel Strikes", zorder=6, edgecolors='black', linewidth=1)

    # Add toe offs for both legs (using raw toe positions)
    ax.scatter(timestamps[lto_idx], left_toe_x[lto_idx], color='blue', s=60, marker='^',
                label="Left Toe Offs", zorder=6, edgecolors='black', linewidth=1)
    ax.scatter(timestamps[rto_idx], right_toe_x[rto_idx], color='red', s=60, marker='^',
                label="Right Toe Offs", zorder=6, edgecolors='black', linewidth=1)

    # Add stance duration arrows for both legs
    add_stance_duration_arrows(ax, lhs_idx, lto_idx, timestamps, lstance_times, 
                              color='blue', alpha=0.8, y_offset=0.15)

    add_stance_duration_arrows(ax, rhs_idx, rto_idx, timestamps, rstance_times, 
                              color='red', alpha=0.8, y_offset=0.05)

    # Add summary statistics text
    stats_text = f"""Stance Duration Statistics:
Left:  Mean={lstance_times.mean():.3f}s, Std={lstance_times.std():.3f}s
Right: Mean={rstance_times.mean():.3f}s, Std={rstance_times.std():.3f}s
Asymmetry: {abs(lstance_times.mean() - rstance_times.mean()):.3f}s
Left leg CV: {(lstance_times.std()/lstance_times.mean()*100):.1f}%
Right leg CV: {(rstance_times.std()/rstance_times.mean()*100):.1f}%"""

    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', 
            facecolor='lightgray', alpha=0.8))

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("X Position (Raw Heel and Toe Positions)")
    ax.set_title("Combined Stance Duration Analysis: Raw Heel and Toe Positions")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('combined_stance_duration_overlay.png', dpi=300, bbox_inches='tight')
    print("Combined stance duration overlay saved as 'combined_stance_duration_overlay.png'")

    # Print detailed comparison
    print(f"\n" + "="*60)
    print("STANCE DURATION COMPARISON")
    print("="*60)
    print(f"Left leg stance times:  {lstance_times}")
    print(f"Right leg stance times: {rstance_times}")
    print(f"\nLeft leg - Mean: {lstance_times.mean():.3f}s, Std: {lstance_times.std():.3f}s")
    print(f"Right leg - Mean: {rstance_times.mean():.3f}s, Std: {rstance_times.std():.3f}s")
    print(f"Mean difference: {abs(lstance_times.mean() - rstance_times.mean()):.3f}s")
    print(f"Left leg CV: {(lstance_times.std()/lstance_times.mean()*100):.1f}%")
    print(f"Right leg CV: {(rstance_times.std()/rstance_times.mean()*100):.1f}%") 



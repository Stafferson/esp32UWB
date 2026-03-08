import serial
import threading
import numpy as np
import time
import statistics
from collections import deque
from scipy.optimize import least_squares
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation

# -----------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------
SERIAL_PORT = 'COM11'  # <--- UPDATE THIS TO YOUR ESP32 COM PORT
BAUD_RATE = 115200
TIMEOUT_SEC = 1.0

# --- FILTER SETTINGS ---
MEDIAN_WINDOW = 5  # Number of range readings to keep for the median filter
EMA_ALPHA = 0.15  # Smoothing factor for the blue dot (0.01 = slow/smooth, 0.99 = fast/jittery)
# ---------------------------

# POSITIONS OF YOUR STATIONS [X, Y, Z] (in meters)
ANCHORS = {
    '11': [0.0, 0.0, 1.6256],
    '22': [-5.9944, 1.3716, 0.0],
    '33': [0.762, 8.2804, 0.0],
    '44': [-5.9944, 8.2804, 0.762]
}

# Store as: {'11': {'q': deque([4.55, 4.56, ...]), 'time': 167888...}, ...}
latest_ranges = {}
filtered_pos = np.array([0.0, 4.0, 0.5])  # Initial 3D guess
lock = threading.Lock()


def serial_listener():
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print(f"✅ Connected to {SERIAL_PORT}")
    except Exception as e:
        print(f"❌ Failed to connect to {SERIAL_PORT}: {e}")
        return

    while True:
        try:
            if ser.in_waiting > 0:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                parts = line.split(',')
                if len(parts) == 2:
                    anchor_id = parts[0].strip()
                    try:
                        dist = float(parts[1].strip())
                        with lock:
                            if anchor_id not in latest_ranges:
                                latest_ranges[anchor_id] = {'q': deque(maxlen=MEDIAN_WINDOW), 'time': 0}

                            latest_ranges[anchor_id]['q'].append(dist)
                            latest_ranges[anchor_id]['time'] = time.time()
                    except ValueError:
                        pass
        except Exception as e:
            print(f"Serial read error: {e}")
            break


def trilaterate_position_3d(ranges, anchors_dict, current_time):
    active_anchors = []
    measured_dists = []

    for aid, data in ranges.items():
        if aid in anchors_dict and (current_time - data['time']) < TIMEOUT_SEC:
            if len(data['q']) == MEDIAN_WINDOW:
                active_anchors.append(anchors_dict[aid])
                # STAGE 1: Median filter to kill multipath spikes
                median_dist = statistics.median(data['q'])
                measured_dists.append(median_dist)

    if len(active_anchors) < 3:
        return None

    active_anchors = np.array(active_anchors)
    measured_dists = np.array(measured_dists)

    def error_func(guess):
        calc_dists = np.linalg.norm(active_anchors - guess, axis=1)
        return calc_dists - measured_dists

    # Solve for 3D [x, y, z]
    result = least_squares(error_func, filtered_pos, loss='soft_l1')
    return result.x


def update_plot(frame):
    global filtered_pos
    current_time = time.time()

    with lock:
        current_ranges = latest_ranges.copy()

    raw_new_pos = trilaterate_position_3d(current_ranges, ANCHORS, current_time)

    if raw_new_pos is not None:
        # Prevent the math from burying the drone underground
        if raw_new_pos[2] < 0:
            raw_new_pos[2] = 0.0

        # STAGE 2: Exponential Moving Average (EMA) to smooth the 3D coordinate
        filtered_pos = (EMA_ALPHA * raw_new_pos) + ((1.0 - EMA_ALPHA) * filtered_pos)

        # Update 3D Scatter Plot
        scat.set_offsets([[filtered_pos[0], filtered_pos[1]]])
        scat.set_3d_properties([filtered_pos[2]], 'z')

    # HUD UI Update
    status_str = "📡 UWB Link Status (3D)\n" + "-" * 22 + "\n"
    active_count = 0

    for aid in ANCHORS.keys():
        if aid in current_ranges:
            data = current_ranges[aid]
            age = current_time - data['time']
            if age < TIMEOUT_SEC and len(data['q']) > 0:
                current_dist = data['q'][-1]
                status_str += f"🟢 A{aid}: {current_dist:>5.2f}m\n"
                active_count += 1
            else:
                status_str += f"🔴 A{aid}: Lost/Buffering\n"
        else:
            status_str += f"⚫ A{aid}: Waiting...\n"

    status_str += "-" * 22 + "\n"
    if active_count >= 3:
        status_str += f"✅ Pos Lock: {active_count}/4\n"
        status_str += f"X:{filtered_pos[0]:.2f} Y:{filtered_pos[1]:.2f} Z:{filtered_pos[2]:.2f}"
    else:
        status_str += f"❌ Pos Lock: {active_count}/4\n(Need 3+ Anchors)"

    hud_text.set_text(status_str)
    return scat, hud_text


# --- Main Setup ---
t = threading.Thread(target=serial_listener, daemon=True)
t.start()

# Setup 3D Plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
ax.set_xlim(-8, 3)
ax.set_ylim(-2, 11)
ax.set_zlim(0, 3)  # Height from floor to 3 meters
ax.set_xlabel('X (meters)')
ax.set_ylabel('Y (meters)')
ax.set_zlabel('Z (meters)')
ax.set_title("UWB 3D Live Tracking (Filtered)")

hud_text = fig.text(0.02, 0.95, "Initializing...", fontsize=12, family='monospace',
                    verticalalignment='top',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="black", alpha=0.8))

for aid, pos in ANCHORS.items():
    ax.scatter(pos[0], pos[1], pos[2], c='r', marker='^', s=150, zorder=3)
    ax.text(pos[0], pos[1], pos[2] + 0.1, f" A{aid}", color='black', weight='bold')

scat = ax.scatter([filtered_pos[0]], [filtered_pos[1]], [filtered_pos[2]], c='b', marker='o', s=200, label='Tag',
                  zorder=4)
ax.legend(loc="upper right")

print("Starting Filtered 3D visualization...")
ani = FuncAnimation(fig, update_plot, interval=50, cache_frame_data=False)
plt.show()
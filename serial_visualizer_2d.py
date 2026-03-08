import serial
import threading
import numpy as np
import time
from scipy.optimize import least_squares
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# -----------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------
SERIAL_PORT = 'COM11'
BAUD_RATE = 115200
TIMEOUT_SEC = 1.0  # Seconds before an anchor is considered "Lost"

# 2D POSITIONS OF YOUR STATIONS [X, Y] (Z-height removed)
ANCHORS = {
    '11': [0.0, 0.0],
    '22': [-5.9944, 1.3716],
    '33': [0.762, 8.2804],
    '44': [-5.9944, 8.2804]
}
# -----------------------------------------------------------

# Store as: {'11': {'dist': 4.55, 'time': 167888...}, ...}
latest_ranges = {}
drone_pos = [0.0, 4.0]  # Initial 2D guess
lock = threading.Lock()


def serial_listener():
    """ Runs in background, reads COM port, updates latest_ranges with timestamps """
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
                            latest_ranges[anchor_id] = {'dist': dist, 'time': time.time()}
                    except ValueError:
                        pass
        except Exception as e:
            print(f"Serial read error: {e}")
            break


def trilaterate_position_2d(ranges, anchors_dict, current_time):
    active_anchors = []
    measured_dists = []

    # Only use anchors that have sent data recently
    for aid, data in ranges.items():
        if aid in anchors_dict and (current_time - data['time']) < TIMEOUT_SEC:
            active_anchors.append(anchors_dict[aid])
            measured_dists.append(data['dist'])

    if len(active_anchors) < 3:
        return None  # Math requires at least 3 active anchors

    active_anchors = np.array(active_anchors)
    measured_dists = np.array(measured_dists)

    def error_func(guess):
        calc_dists = np.linalg.norm(active_anchors - guess, axis=1)
        return calc_dists - measured_dists

    # Solve for 2D [x, y]
    result = least_squares(error_func, drone_pos, loss='soft_l1')
    return result.x


def update_plot(frame):
    global drone_pos
    current_time = time.time()

    with lock:
        current_ranges = latest_ranges.copy()

    # 1. Update the 2D Math
    new_pos = trilaterate_position_2d(current_ranges, ANCHORS, current_time)
    if new_pos is not None:
        drone_pos = new_pos
        # Update matplotlib scatter plot offsets for 2D
        scat.set_offsets([[drone_pos[0], drone_pos[1]]])

    # 2. Update the HUD UI
    status_str = "📡 UWB Link Status (2D)\n" + "-" * 22 + "\n"
    active_count = 0

    for aid in ANCHORS.keys():
        if aid in current_ranges:
            data = current_ranges[aid]
            age = current_time - data['time']
            if age < TIMEOUT_SEC:
                status_str += f"🟢 A{aid}: {data['dist']:>5.2f}m\n"
                active_count += 1
            else:
                status_str += f"🔴 A{aid}: {data['dist']:>5.2f}m (Lost)\n"
        else:
            status_str += f"⚫ A{aid}: Waiting...\n"

    status_str += "-" * 22 + "\n"
    if active_count >= 3:
        status_str += f"✅ Pos Lock: {active_count}/4\n"
        status_str += f"X:{drone_pos[0]:.2f} Y:{drone_pos[1]:.2f}"
    else:
        status_str += f"❌ Pos Lock: {active_count}/4\n(Need 3+ Anchors)"

    hud_text.set_text(status_str)
    return scat, hud_text


# --- Main Setup ---
t = threading.Thread(target=serial_listener, daemon=True)
t.start()

# Setup 2D Plot
fig, ax = plt.subplots(figsize=(10, 8))
# Adjusted limits to fit your specific room layout (-6 to +2 on X, 0 to 10 on Y)
ax.set_xlim(-8, 3)
ax.set_ylim(-2, 11)
ax.set_aspect('equal') # Keeps the grid squares perfectly square
ax.set_xlabel('X (meters)')
ax.set_ylabel('Y (meters)')
ax.set_title("UWB 2D Live Tracking (Top-Down)")
ax.grid(True, linestyle='--', alpha=0.6)

# Create the HUD Text Box overlay
hud_text = fig.text(0.02, 0.95, "Initializing...", fontsize=12, family='monospace',
                    verticalalignment='top',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="black", alpha=0.8))

# Plot Anchors (Red Triangles)
for aid, pos in ANCHORS.items():
    ax.scatter(pos[0], pos[1], c='r', marker='^', s=150, zorder=3)
    ax.text(pos[0] + 0.2, pos[1] + 0.2, f" A{aid}", color='black', weight='bold')

# Plot Drone (Blue Dot)
scat = ax.scatter([drone_pos[0]], [drone_pos[1]], c='b', marker='o', s=200, label='Tag', zorder=4)
ax.legend(loc="upper right")

print("Starting 2D visualization...")
ani = FuncAnimation(fig, update_plot, interval=50, cache_frame_data=False)
plt.show()
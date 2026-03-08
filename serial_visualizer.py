import serial
import threading
import numpy as np
import time
from scipy.optimize import least_squares
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation

# -----------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------
SERIAL_PORT = 'COM11'  # <--- UPDATE THIS TO YOUR ESP32 COM PORT
BAUD_RATE = 115200
TIMEOUT_SEC = 1.0  # Seconds before an anchor is considered "Lost"

# POSITIONS OF YOUR STATIONS (Measure these in meters!)
ANCHORS = {
    '11': [0.0, 0.0, 1.2446],  # Anchor 1: High
    '22': [-5.9944, 1.3716, 0.0],  # Anchor 2: High
    '33': [0.762, 8.2804, 0.0],  # Anchor 3: High
    '44': [-5.9944, 8.2804, 0.762]  # Anchor 4: Low (Floor)
}
# -----------------------------------------------------------

# Store as: {'11': {'dist': 4.55, 'time': 167888...}, ...}
latest_ranges = {}
drone_pos = [2.5, 2.5, 1.0]  # Initial guess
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


def trilaterate_position(ranges, anchors_dict, current_time):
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

    result = least_squares(error_func, drone_pos, loss='soft_l1')
    return result.x


def update_plot(frame):
    global drone_pos
    current_time = time.time()

    with lock:
        current_ranges = latest_ranges.copy()

    # 1. Update the 3D Math
    new_pos = trilaterate_position(current_ranges, ANCHORS, current_time)
    if new_pos is not None:
        drone_pos = new_pos
        scat.set_offsets([drone_pos[0], drone_pos[1]])
        scat.set_3d_properties([drone_pos[2]], 'z')

    # 2. Update the HUD UI
    status_str = "📡 UWB Link Status\n" + "-" * 20 + "\n"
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

    status_str += "-" * 20 + "\n"
    if active_count >= 3:
        status_str += f"✅ Pos Lock: {active_count}/4\n"
        status_str += f"X:{drone_pos[0]:.2f} Y:{drone_pos[1]:.2f} Z:{drone_pos[2]:.2f}"
    else:
        status_str += f"❌ Pos Lock: {active_count}/4\n(Need 3+ Anchors)"

    hud_text.set_text(status_str)

    return scat, hud_text


# --- Main Setup ---
t = threading.Thread(target=serial_listener, daemon=True)
t.start()

# Setup Plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
ax.set_xlim(-10, 10)
ax.set_ylim(0, 10)
ax.set_zlim(0, 5)
ax.set_xlabel('X (meters)')
ax.set_ylabel('Y (meters)')
ax.set_zlabel('Z (meters)')
ax.set_title("UWB 3D Live Tracking")

# Create the HUD Text Box overlay
hud_text = fig.text(0.02, 0.95, "Initializing...", fontsize=12, family='monospace',
                    verticalalignment='top',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="black", alpha=0.8))

# Plot Anchors (Red Triangles)
for aid, pos in ANCHORS.items():
    ax.scatter(pos[0], pos[1], pos[2], c='r', marker='^', s=100)
    ax.text(pos[0], pos[1], pos[2], f" A{aid}", color='black', weight='bold')

# Plot Drone (Blue Dot)
scat = ax.scatter([drone_pos[0]], [drone_pos[1]], [drone_pos[2]], c='b', marker='o', s=200, label='Tag')
ax.legend(loc="upper right")

print("Starting 3D visualization...")
ani = FuncAnimation(fig, update_plot, interval=50, cache_frame_data=False)
plt.show()
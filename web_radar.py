import eventlet
eventlet.monkey_patch()

from flask import Flask, render_template
from flask_socketio import SocketIO
import threading
import time
import math
import numpy as np
import serial

app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app, async_mode='eventlet', cors_allowed_origins="*")

BAUD_RATE = 256000
HEADER = b'\xAA\xFF'
FOOTER = b'\x55\xCC'
PORTS = ['/dev/ttyUSB0', '/dev/ttyUSB1', '/dev/ttyUSB2']
latest_targets = {p: [] for p in PORTS}
data_lock = threading.Lock()

def calculate_risk(distance_m, velocity_m_s, angle_rad):
    w1 = 1.0
    w2 = 1.0
    epsilon = 0.1
    C = max(0.0, math.cos(angle_rad))
    static_risk = w2 * (1.0 / (distance_m + epsilon))
    dynamic_risk = 0.0
    if velocity_m_s > 0:
        dynamic_risk = w1 * ((velocity_m_s ** 2) / (distance_m + epsilon))
    return (dynamic_risk + static_risk) * C

class RadarFusionEngine:
    def __init__(self, merge_threshold_mm=700.0, smoothing_alpha=0.3, track_timeout_frames=5):
        self.merge_threshold = merge_threshold_mm
        self.smoothing_alpha = smoothing_alpha
        self.track_timeout_frames = track_timeout_frames
        self.tracked_targets = {}
        self.next_target_id = 1
        self.tracking_distance_limit = 1000.0
        self.sensor_configs = {
            '/dev/ttyUSB0': {'name': 'Front', 'x_offset': 0,   'y_offset': 100,  'angle_deg': 0},
            '/dev/ttyUSB1': {'name': 'Left',  'x_offset': -100,'y_offset': 0,    'angle_deg': 90},
            '/dev/ttyUSB2': {'name': 'Right', 'x_offset': 100, 'y_offset': 0,    'angle_deg': -90},
        }
        self.transform_matrices = {}
        for port, cfg in self.sensor_configs.items():
            theta = np.radians(cfg['angle_deg'])
            c, s = np.cos(theta), np.sin(theta)
            rotation = np.array(((c, -s), (s, c)))
            translation = np.array((cfg['x_offset'], cfg['y_offset']))
            self.transform_matrices[port] = (rotation, translation)

    def local_to_global(self, port, targets):
        if not targets:
            return np.empty((0, 2))
        rotation, translation = self.transform_matrices[port]
        local_pts = np.array([[t['x'], t['y']] for t in targets])
        global_pts = (rotation @ local_pts.T).T + translation
        return global_pts

    def fuse_targets(self, all_global_points):
        if len(all_global_points) == 0:
            return []
        points = np.vstack(all_global_points)
        if len(points) == 1:
            return points.tolist()
        diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
        dist_matrix = np.linalg.norm(diff, axis=-1)
        merged_points = []
        used_indices = set()
        for i in range(len(points)):
            if i in used_indices:
                continue
            close_indices = np.where(dist_matrix[i] < self.merge_threshold)[0]
            group_points = points[close_indices]
            merged_pos = np.mean(group_points, axis=0)
            merged_points.append(merged_pos.tolist())
            used_indices.update(close_indices)
        return merged_points

    def update_tracking(self, merged_points):
        current_frame_targets = {}
        unmatched_new = list(merged_points)
        old_ids = list(self.tracked_targets.keys())

        for old_id in old_ids:
            old_info = self.tracked_targets[old_id]
            old_pos = np.array(old_info['pos'])
            if not unmatched_new:
                old_info['missed_frames'] += 1
                if old_info['missed_frames'] < self.track_timeout_frames:
                    current_frame_targets[old_id] = old_info
                continue
            dists = [np.linalg.norm(np.array(new_pos) - old_pos) for new_pos in unmatched_new]
            min_idx = np.argmin(dists)
            if dists[min_idx] < self.tracking_distance_limit:
                new_pos = np.array(unmatched_new[min_idx])
                smoothed_pos = self.smoothing_alpha * new_pos + (1.0 - self.smoothing_alpha) * old_pos
                old_dist = np.linalg.norm(old_pos)
                new_dist = np.linalg.norm(smoothed_pos)
                dt = 0.1
                velocity_m_s = ((old_dist - new_dist) / 1000.0) / dt
                old_v = old_info.get('velocity', 0.0)
                smoothed_v = 0.3 * velocity_m_s + 0.7 * old_v
                distance_m = new_dist / 1000.0
                angle_rad = math.atan2(smoothed_pos[0], smoothed_pos[1])
                risk = calculate_risk(distance_m, smoothed_v, angle_rad)
                current_frame_targets[old_id] = {'pos': smoothed_pos.tolist(), 'missed_frames': 0, 'velocity': smoothed_v, 'risk': risk}
                unmatched_new.pop(min_idx)
            else:
                old_info['missed_frames'] += 1
                if old_info['missed_frames'] < self.track_timeout_frames:
                    current_frame_targets[old_id] = old_info

        for new_pos in unmatched_new:
            current_frame_targets[self.next_target_id] = {'pos': new_pos, 'missed_frames': 0, 'velocity': 0.0, 'risk': 0.0}
            self.next_target_id += 1

        self.tracked_targets = current_frame_targets
        return self.tracked_targets

def decode_value(low_byte, high_byte):
    value = (high_byte & 0x7F) << 8 | low_byte
    if (high_byte & 0x80) == 0 and value != 0:
        value = -value
    return value

def parse_target_data(data, target_id):
    if len(data) < 8: return None
    x = decode_value(data[0], data[1])
    y = decode_value(data[2], data[3])
    speed = decode_value(data[4], data[5])
    if x == 0 and y == 0 and speed == 0: return None
    return {"id": target_id, "x": x, "y": y, "speed": speed}

def sensor_reader_thread(port_name):
    try:
        ser = serial.Serial(port_name, BAUD_RATE, timeout=0.1)
        buffer = b''
        while True:
            if ser.in_waiting > 0:
                buffer += ser.read(ser.in_waiting)
            header_idx = buffer.find(HEADER)
            if header_idx != -1:
                buffer = buffer[header_idx:]
                if len(buffer) >= 30:
                    if buffer[28:30] == FOOTER:
                        frame = buffer[:30]
                        buffer = buffer[30:]
                        targets = []
                        t1 = parse_target_data(frame[4:12], 1)
                        t2 = parse_target_data(frame[12:20], 2)
                        t3 = parse_target_data(frame[20:28], 3)
                        for t in [t1, t2, t3]:
                            if t:
                                distance = (t['x']**2 + t['y']**2)**0.5
                                if 400 < distance < 4000 and abs(t['speed']) > 1:
                                    targets.append(t)
                        with data_lock:
                            latest_targets[port_name] = targets
                    else:
                        buffer = buffer[2:]
            time.sleep(0.005)
    except Exception as e:
        with data_lock:
            latest_targets[port_name] = [{"error": str(e)}]

fusion = RadarFusionEngine(merge_threshold_mm=700.0, smoothing_alpha=0.3, track_timeout_frames=5)

def background_thread():
    while True:
        all_global_pts = []
        with data_lock:
            for p in PORTS:
                targets = latest_targets[p]
                if targets and "error" not in targets[0]:
                    global_pts = fusion.local_to_global(p, targets)
                    if len(global_pts) > 0:
                        all_global_pts.append(global_pts)

        merged_points = fusion.fuse_targets(all_global_pts)
        tracked_targets = fusion.update_tracking(merged_points)

        # Emit data to clients
        data_to_send = []
        for tid, info in tracked_targets.items():
            pos = info['pos']
            data_to_send.append({
                'id': tid,
                'x': pos[0],
                'y': pos[1],
                'velocity': info.get('velocity', 0.0),
                'risk': info.get('risk', 0.0),
                'lost': info['missed_frames'] > 0
            })
        
        socketio.emit('radar_update', {'targets': data_to_send})
        time.sleep(0.1)

@app.route('/')
def index():
    return render_template('index.html')

if __name__ == '__main__':
    print("=== Starting Web GUI Server on port 5000 ===")
    for p in PORTS:
        t = threading.Thread(target=sensor_reader_thread, args=(p,), daemon=True)
        t.start()
    
    socketio.start_background_task(background_thread)
    socketio.run(app, host='0.0.0.0', port=5000)

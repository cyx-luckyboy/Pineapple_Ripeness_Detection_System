#!/usr/bin/env python3
"""
🍍 菠萝成熟度检测系统 - 完整Web版
基于 YOLOv8n 的菠萝成熟度识别系统
作者: 毕业设计项目
"""

import os
import cv2
import numpy as np
import time
import json
import uuid
import logging
import sqlite3
import hashlib
from datetime import datetime, timedelta
from functools import wraps

from flask import (
    Flask, request, jsonify, send_file, render_template, 
    redirect, url_for, session, g, flash
)
from werkzeug.utils import secure_filename
import threading

# ============ 配置 ============
CONFIG = {
    'SECRET_KEY': 'pineapple_thesis_2024_secret_key',
    'DATABASE': 'pineapple_system.db',
    'upload_folder': 'static/uploads',
    'output_folder': 'static/results',
    'thumbnail_folder': 'static/thumbnails',
    'allowed_image_exts': {'jpg', 'jpeg', 'png'},
    'allowed_video_exts': {'mp4', 'avi'},
    'max_image_size': 10 * 1024 * 1024,  # 10MB
    'max_video_size': 100 * 1024 * 1024,  # 100MB
    # 本机摄像头配置（Windows 推荐 CAP_DSHOW，避免多开/黑屏）
    'camera_index': 0,
    'camera_backend': 'CAP_DSHOW',  # CAP_DSHOW | CAP_MSMF | None
    'camera_conf_threshold': 0.25,
    'camera_detect_every_n_frames': 5,
}

# 检测器配置
DETECTOR_CONFIG = {
    'model_path': 'weights/pineapple_best.pt',
    'img_size': 640,
    'conf_threshold': 0.25,
    'nms_threshold': 0.45,
    'classes': ['Un_Ripe', 'Semi_Ripe', 'Ripe'],
    'class_colors': {
        'Un_Ripe': (0, 0, 255),       # 红色 - 未成熟
        'Semi_Ripe': (0, 165, 255),   # 橙色 - 半成熟
        'Ripe': (0, 255, 0),          # 绿色 - 成熟
    },
    'class_names_cn': {
        'Un_Ripe': '未成熟',
        'Semi_Ripe': '半成熟',
        'Ripe': '成熟',
    }
}

# 全局检测器
detector = None
detector_lock = threading.Lock()

# 摄像头全局状态
camera_lock = threading.Lock()
current_camera_frame = None
current_camera_results = []
camera_running = False
camera_cap = None

# ============ Flask应用 ============
app = Flask(__name__)
app.config.from_mapping(CONFIG)

# ============ 数据库 ============
def get_db():
    """获取数据库连接"""
    if 'db' not in g:
        g.db = sqlite3.connect(CONFIG['DATABASE'])
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(exception):
    """关闭数据库连接"""
    db = g.pop('db', None)
    if db is not None:
        db.close()

def init_db():
    """初始化数据库"""
    db = get_db()
    
    # 用户表
    db.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            email TEXT,
            role TEXT DEFAULT 'user',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # 检测记录表
    db.execute('''
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            filename TEXT,
            file_path TEXT,
            result_path TEXT,
            detections_json TEXT,
            results_summary TEXT,
            conf_threshold REAL,
            inference_time REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    db.commit()
    
    # 创建默认管理员账户
    cursor = db.execute('SELECT id FROM users WHERE username = ?', ('admin',))
    if cursor.fetchone() is None:
        password_hash = hashlib.sha256('admin123'.encode()).hexdigest()
        db.execute(
            'INSERT INTO users (username, password, email, role) VALUES (?, ?, ?, ?)',
            ('admin', password_hash, 'admin@example.com', 'admin')
        )
        db.commit()

# ============ 认证装饰器 ============
def login_required(f):
    """登录Required装饰器"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            if request.is_json:
                return jsonify({'status': 'error', 'error': '请先登录'}), 401
            return redirect(url_for('login_page'))
        return f(*args, **kwargs)
    return decorated_function

def admin_required(f):
    """管理员Required装饰器"""
    @wraps(f)
    @login_required
    def decorated_function(*args, **kwargs):
        db = get_db()
        user = db.execute('SELECT role FROM users WHERE id = ?', (session['user_id'],)).fetchone()
        if user['role'] != 'admin':
            return jsonify({'status': 'error', 'error': '需要管理员权限'}), 403
        return f(*args, **kwargs)
    return decorated_function

# ============ 检测器类 ============
class PineappleDetector:
    """菠萝检测器"""
    
    def __init__(self, config):
        self.config = config
        self.model = None
        self.use_simulation = False
        self.load_model()
    
    def load_model(self):
        """加载YOLO模型"""
        try:
            from ultralytics import YOLO
            model_path = self.config.get('model_path', 'weights/best.pt')
            
            if os.path.exists(model_path):
                logging.info(f"加载模型: {model_path}")
                self.model = YOLO(model_path)
                logging.info("✅ 模型加载成功")
            else:
                logging.warning(f"模型文件不存在: {model_path}")
                self.use_simulation = True
                
        except Exception as e:
            logging.error(f"模型加载失败: {e}")
            self.use_simulation = True
    
    def detect_image(self, image_path, conf_threshold=0.25):
        """检测图片"""
        start_time = time.time()
        detections = []
        
        if self.model is None:
            return {'detections': [], 'inference_time': 0, 'error': '模型未加载'}
        
        try:
            results = self.model(image_path, conf=conf_threshold, verbose=False)
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        xyxy = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0])
                        cls_id = int(box.cls[0])
                        
                        x1, y1, x2, y2 = map(int, xyxy)
                        bw = x2 - x1
                        bh = y2 - y1
                        
                        cls_name = self.config['classes'][cls_id] if cls_id < len(self.config['classes']) else 'Unknown'
                        
                        detections.append({
                            'class': cls_name,
                            'class_cn': self.config['class_names_cn'].get(cls_name, cls_name),
                            'confidence': round(conf, 4),
                            'bbox': [int(x1), int(y1), int(bw), int(bh)]
                        })
            
            inference_time = time.time() - start_time
            
            return {
                'detections': detections,
                'inference_time': round(inference_time, 4),
                'total': len(detections)
            }
            
        except Exception as e:
            logging.error(f"检测失败: {e}")
            return {'detections': [], 'inference_time': 0, 'error': str(e)}

    def detect_video(self, video_path, conf_threshold=0.25, sample_interval=10):
        """检测视频 — 采样帧检测，输出带标注视频"""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return {'error': '无法打开视频文件'}

            fps = int(cap.get(cv2.CAP_PROP_FPS))
            if fps <= 0:
                fps = 25
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if width <= 0 or height <= 0:
                width, height = 640, 480

            if sample_interval <= 0:
                sample_interval = 1

            # 输出视频
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_filename = f"video_result_{timestamp}.mp4"
            output_path = os.path.join(CONFIG['output_folder'], output_filename)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

            frame_count = 0
            all_detections = []
            frame_results = []
            total_inference_time = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # 按间隔采样检测
                if frame_count % sample_interval == 0:
                    # 直接对内存帧推理，避免 Windows 临时文件句柄占用问题
                    result = self.detect_image(frame, conf_threshold)
                    total_inference_time += result.get('inference_time', 0)
                    frame_detections = result.get('detections', [])
                    all_detections.extend(frame_detections)
                    frame_results.append({
                        'frame': frame_count,
                        'detections': frame_detections
                    })
                else:
                    frame_detections = frame_results[-1]['detections'] if frame_results else []

                # 绘制当前帧结果
                annotated = draw_detections(frame.copy(), frame_detections)

                # 在帧上显示统计信息
                ripe = sum(1 for d in frame_detections if d['class'] == 'Ripe')
                semi = sum(1 for d in frame_detections if d['class'] == 'Semi_Ripe')
                unripe = sum(1 for d in frame_detections if d['class'] == 'Un_Ripe')
                label = f"Frame {frame_count} | 🟢{ripe} 🟠{semi} 🔴{unripe}"
                cv2.putText(annotated, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                out.write(annotated)

            cap.release()
            out.release()

            # 汇总统计
            results_summary = {
                'ripe': sum(1 for d in all_detections if d['class'] == 'Ripe'),
                'semi_ripe': sum(1 for d in all_detections if d['class'] == 'Semi_Ripe'),
                'unripe': sum(1 for d in all_detections if d['class'] == 'Un_Ripe'),
            }

            return {
                'result_path': '/' + output_path,
                'detections': all_detections,
                'frame_results': frame_results,
                'results': results_summary,
                'total_frames': total_frames,
                'sampled_frames': len(frame_results),
                'inference_time': round(total_inference_time, 4),
            }
        except Exception as e:
            logging.error(f"视频检测失败: {e}")
            return {'error': str(e)}

# ============ 工具函数 ============
def ensure_dirs():
    """确保目录存在"""
    for folder in [CONFIG['upload_folder'], CONFIG['output_folder'], CONFIG['thumbnail_folder']]:
        os.makedirs(folder, exist_ok=True)

def draw_detections(image, detections, show_labels=True, show_conf=True):
    """在图像上绘制检测结果"""
    for det in detections:
        x1, y1, bw, bh = det['bbox']
        color = DETECTOR_CONFIG['class_colors'][det['class']]
        
        # 绘制边界框
        cv2.rectangle(image, (x1, y1), (x1+bw, y1+bh), color, 3)
        
        if show_labels:
            # 准备标签
            if show_conf:
                en_map = {'Ripe': 'Ripe', 'Semi_Ripe': 'Semi-Ripe', 'Un_Ripe': 'Unripe'}
                label = f"Pineapple-{en_map.get(det['class'], det['class'])} {det['confidence']:.2f}"
            else:
                label = det['class_cn']
            
            # 绘制标签背景
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(image, (x1, y1-label_h-15), (x1+label_w, y1), color, -1)
            cv2.putText(image, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return image

def hash_password(password):
    """密码哈希"""
    return hashlib.sha256(password.encode()).hexdigest()

def save_detection_record(user_id, filename, file_path, result_path, detections, conf_threshold, inference_time):
    """保存检测记录"""
    db = get_db()
    
    # 统计各类别数量
    results_summary = {'ripe': 0, 'semi_ripe': 0, 'unripe': 0}
    for det in detections:
        if det['class'] == 'Ripe':
            results_summary['ripe'] += 1
        elif det['class'] == 'Semi_Ripe':
            results_summary['semi_ripe'] += 1
        else:
            results_summary['unripe'] += 1
    
    db.execute('''
        INSERT INTO detections 
        (user_id, filename, file_path, result_path, detections_json, results_summary, conf_threshold, inference_time)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        user_id,
        filename,
        file_path,
        result_path,
        json.dumps(detections, ensure_ascii=False),
        json.dumps(results_summary, ensure_ascii=False),
        conf_threshold,
        inference_time
    ))
    db.commit()
    
    return db.execute('SELECT last_insert_rowid() as id').fetchone()['id']

# ============ 页面路由 ============

@app.route('/')
def index_page():
    """主页"""
    return render_template('index.html')

@app.route('/login')
def login_page():
    """登录页"""
    if 'user_id' in session:
        return redirect(url_for('index_page'))
    return render_template('login.html')

@app.route('/register')
def register_page():
    """注册页"""
    if 'user_id' in session:
        return redirect(url_for('index_page'))
    return render_template('register.html')

@app.route('/user/profile')
@login_required
def profile_page():
    """个人中心"""
    db = get_db()
    user = db.execute('SELECT * FROM users WHERE id = ?', (session['user_id'],)).fetchone()
    
    # 获取用户检测统计
    stats = db.execute('''
        SELECT COUNT(*) as total, 
               SUM(CASE WHEN results_summary LIKE '%ripe%' THEN 1 ELSE 0 END) as with_ripe
        FROM detections WHERE user_id = ?
    ''', (session['user_id'],)).fetchone()
    
    return render_template('profile.html', user=user, stats=stats)

@app.route('/upload')
@login_required
def upload_page():
    """上传检测页面"""
    return render_template('upload.html')

@app.route('/history')
@login_required
def history_page():
    """历史记录页面"""
    return render_template('history.html')

@app.route('/settings')
@login_required
def settings_page():
    """设置页面"""
    return render_template('settings.html')

@app.route('/help')
def help_page():
    """帮助页面"""
    return render_template('help.html')

@app.route('/about')
def about_page():
    """关于页面"""
    return render_template('about.html')



# ============ 摄像头实时检测 ============
from flask import Response as FlaskResponse

# 演示模式用的示例图片
def get_demo_images():
    """获取演示用的示例图片"""
    uploads_dir = CONFIG['upload_folder']
    if not os.path.exists(uploads_dir):
        return []
    files = [f for f in os.listdir(uploads_dir) if f.endswith('.jpg') or f.endswith('.png')]
    return [os.path.join(uploads_dir, f) for f in files[:10]]  # 最多10张


def _open_local_camera():
    """打开本机摄像头（单例占用），返回 cv2.VideoCapture 或 None"""
    index = int(app.config.get('camera_index', 0))
    backend = app.config.get('camera_backend', None)
    cap = None
    try:
        if backend == 'CAP_DSHOW':
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        elif backend == 'CAP_MSMF':
            cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
        else:
            cap = cv2.VideoCapture(index)
    except Exception:
        cap = None

    if cap is None or not cap.isOpened():
        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass
        return None

    # 尽量固定输出尺寸，降低前端/推理抖动
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def _ensure_camera_thread():
    """确保后台摄像头线程在运行（只启动一次）"""
    global camera_cap, camera_running
    with camera_lock:
        if camera_running:
            return
        camera_running = True

    def _loop():
        global camera_cap, current_camera_frame, current_camera_results, camera_running
        cap = None
        frame_count = 0
        demo_mode = False
        demo_images = []
        demo_idx = 0
        last_detections = []

        try:
            cap = _open_local_camera()
            if cap is None:
                demo_images = get_demo_images()
                demo_mode = bool(demo_images)

            with camera_lock:
                camera_cap = cap

            while True:
                with camera_lock:
                    running = camera_running
                if not running:
                    break

                if demo_mode:
                    img_path = demo_images[demo_idx % len(demo_images)]
                    frame = cv2.imread(img_path)
                    if frame is None:
                        demo_idx += 1
                        time.sleep(0.05)
                        continue
                    if frame_count % 30 == 0:
                        demo_idx += 1
                else:
                    if cap is None or (not cap.isOpened()):
                        # 摄像头断开后尝试重连
                        cap = _open_local_camera()
                        with camera_lock:
                            camera_cap = cap
                        time.sleep(0.2)
                        continue

                    ret, frame = cap.read()
                    if not ret or frame is None:
                        time.sleep(0.02)
                        continue

                frame_count += 1
                frame_small = cv2.resize(frame, (640, 480))

                # 采样推理：每 N 帧检测一次，提升流畅度
                sample_n = int(app.config.get('camera_detect_every_n_frames', 5))
                if sample_n <= 0:
                    sample_n = 1

                detections = last_detections
                if frame_count % sample_n == 0:
                    try:
                        # detector.detect_image 支持 numpy 图像（ultralytics 接受 ndarray）
                        result = detector.detect_image(frame_small, app.config.get('camera_conf_threshold', 0.25)) if detector else {'detections': []}
                        detections = result.get('detections', []) or []
                        last_detections = detections
                    except Exception:
                        detections = []
                        last_detections = []

                annotated = draw_detections(frame_small.copy(), detections)
                if demo_mode:
                    cv2.putText(annotated, "DEMO MODE", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

                with camera_lock:
                    current_camera_frame = annotated
                    current_camera_results = detections

                time.sleep(0.001)
        finally:
            try:
                if cap is not None:
                    cap.release()
            except Exception:
                pass
            with camera_lock:
                camera_cap = None
                current_camera_frame = None
                current_camera_results = []
                camera_running = False

    t = threading.Thread(target=_loop, daemon=True)
    t.start()


def generate_camera_stream():
    """读取后台缓存帧，输出 mjpeg 流"""
    # 启动后台线程（如果没启动）
    _ensure_camera_thread()

    while True:
        with camera_lock:
            frame = None if current_camera_frame is None else current_camera_frame.copy()
            running = camera_running

        if not running:
            # 线程退出，给出占位图
            frame = np.full((480, 640, 3), 240, dtype=np.uint8)
            cv2.putText(frame, "Camera stopped", (170, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)

        if frame is None:
            time.sleep(0.05)
            continue

        ok, buf = cv2.imencode('.jpg', frame)
        if not ok:
            time.sleep(0.02)
            continue
        try:
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        except (GeneratorExit, OSError):
            break
        time.sleep(0.033)  # ~30fps

def generate_camera_frames(cap, frame_id):
    """生成摄像头帧，用于mjpeg流"""
    global current_camera_frame, current_camera_results, camera_running
    camera_running = True
    frame_count = 0
    demo_mode = False
    demo_images = []
    demo_idx = 0
    
    # 检查是否进入演示模式
    if cap is None or not cap.isOpened():
        demo_images = get_demo_images()
        if demo_images:
            demo_mode = True
            print(f"[Camera] Stream {frame_id}: Demo mode with {len(demo_images)} images")
        else:
            print(f"[Camera] Stream {frame_id}: No camera, no demo images")

    try:
        while True:
            # ===== 演示模式：循环播放示例图片 =====
            if demo_mode:
                img_path = demo_images[demo_idx % len(demo_images)]
                frame = cv2.imread(img_path)
                if frame is None:
                    demo_idx += 1
                    continue
                
                frame = cv2.resize(frame, (640, 480))
                frame_count += 1
                
                # 每 30 帧切换一张图 (~1秒)
                if frame_count % 30 == 0:
                    demo_idx += 1
                
                # 模拟检测（每5帧检测一次）
                detections = []
                if frame_count % 5 == 0:
                    with camera_lock:
                        result = detector.detect_image(frame, 0.25) if detector else {'detections': []}
                        detections = result.get('detections', [])
                        current_camera_results = detections
                
                annotated = draw_detections(frame.copy(), detections)
                
                # 添加演示模式水印
                cv2.putText(annotated, "DEMO MODE", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                cv2.putText(annotated, f"Image {demo_idx % len(demo_images) + 1}/{len(demo_images)}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                with camera_lock:
                    current_camera_frame = annotated
                
                _, buf = cv2.imencode('.jpg', annotated)
                try:
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                except (GeneratorExit, OSError):
                    break
                time.sleep(0.033)
                continue
            
            # ===== 真实摄像头模式 =====
            if cap is None or not cap.isOpened():
                # 无摄像头也无演示图
                import numpy as np
                frame = np.full((480, 640, 3), 240, dtype=np.uint8)
                cv2.putText(frame, "No camera detected", (160, 220), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
                cv2.putText(frame, "No demo images available", (120, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1)
                _, buf = cv2.imencode('.jpg', frame)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                time.sleep(0.5)
                continue

            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1)
                continue

            frame_count += 1
            frame_small = cv2.resize(frame, (640, 480))

            # 检测（缩小图加速，只在采样帧检测）
            detections = []
            if frame_count % 5 == 0:
                with camera_lock:
                    result = detector.detect_image(frame_small, 0.25) if detector else {'detections': []}
                    detections = result.get('detections', [])
                    current_camera_results = detections

            annotated = draw_detections(frame_small.copy(), detections)
            with camera_lock:
                current_camera_frame = annotated

            _, buf = cv2.imencode('.jpg', annotated)
            try:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            except (GeneratorExit, OSError):
                break
            time.sleep(0.033)  # ~30fps
    finally:
        camera_running = False
        if cap is not None:
            cap.release()
        print(f"[Camera] Stream {frame_id} ended")

@app.route('/camera')
@login_required
def camera_page():
    """摄像头实时检测页面"""
    return render_template('camera.html')

@app.route('/camera_feed')
def camera_feed():
    """摄像头视频流"""
    return FlaskResponse(
        generate_camera_stream(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/api/camera/stats')
@login_required
def api_camera_stats():
    """获取摄像头实时统计"""
    with camera_lock:
        results = current_camera_results
    
    ripe = sum(1 for d in results if d['class'] == 'Ripe')
    semi = sum(1 for d in results if d['class'] == 'Semi_Ripe')
    unripe = sum(1 for d in results if d['class'] == 'Un_Ripe')
    avg_conf = round(sum(d['confidence'] for d in results) / len(results), 4) if results else 0
    
    return jsonify({
        'status': 'success',
        'total': len(results),
        'ripe': ripe, 'semi_ripe': semi, 'unripe': unripe,
        'avg_confidence': avg_conf,
        'detections': results
    })

@app.route('/api/camera/stop', methods=['POST'])
@login_required
def api_camera_stop():
    """关闭摄像头实时检测线程并释放设备"""
    global camera_running, camera_cap, current_camera_frame, current_camera_results

    cap = None
    with camera_lock:
        camera_running = False
        cap = camera_cap
        camera_cap = None
        current_camera_frame = None
        current_camera_results = []

    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass

    return jsonify({'status': 'success', 'message': '摄像头已关闭'})

@app.route('/api/camera/capture', methods=['POST'])
@login_required
def api_camera_capture():
    """抓拍当前摄像头帧并保存"""
    global current_camera_frame
    
    with camera_lock:
        if current_camera_frame is None:
            return jsonify({'status': 'error', 'error': '无图像'}), 400
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"capture_{timestamp}.jpg"
        filepath = os.path.join(CONFIG['upload_folder'], filename)
        cv2.imwrite(filepath, current_camera_frame)
        
        # 同步检测并保存记录
        results = current_camera_results
        results_summary = {
            'ripe': sum(1 for d in results if d['class'] == 'Ripe'),
            'semi_ripe': sum(1 for d in results if d['class'] == 'Semi_Ripe'),
            'unripe': sum(1 for d in results if d['class'] == 'Un_Ripe'),
        }
        record_id = save_detection_record(
            session['user_id'], filename, '/' + filepath, '/' + filepath,
            results, 0.25, 0
        )
    
    return jsonify({
        'status': 'success',
        'filename': filename,
        'path': '/' + filepath,
        'results': results_summary,
        'record_id': record_id
    })

# ============ API路由 ============

@app.route('/api/auth/register', methods=['POST'])
def api_register():
    """用户注册"""
    data = request.get_json() or {}
    username = data.get('username', '').strip()
    password = data.get('password', '')
    email = data.get('email', '').strip()
    
    if not username or not password:
        return jsonify({'status': 'error', 'error': '用户名和密码不能为空'}), 400
    
    if len(username) < 3 or len(username) > 20:
        return jsonify({'status': 'error', 'error': '用户名长度应在3-20个字符之间'}), 400
    
    if len(password) < 6:
        return jsonify({'status': 'error', 'error': '密码长度至少6个字符'}), 400
    
    db = get_db()
    
    # 检查用户名是否存在
    if db.execute('SELECT id FROM users WHERE username = ?', (username,)).fetchone():
        return jsonify({'status': 'error', 'error': '用户名已存在'}), 400
    
    # 创建用户
    password_hash = hash_password(password)
    db.execute(
        'INSERT INTO users (username, password, email) VALUES (?, ?, ?)',
        (username, password_hash, email)
    )
    db.commit()
    
    return jsonify({'status': 'success', 'message': '注册成功！请登录'})

@app.route('/api/auth/login', methods=['POST'])
def api_login():
    """用户登录"""
    data = request.get_json() or {}
    username = data.get('username', '').strip()
    password = data.get('password', '')
    
    if not username or not password:
        return jsonify({'status': 'error', 'error': '用户名和密码不能为空'}), 400
    
    db = get_db()
    user = db.execute(
        'SELECT * FROM users WHERE username = ? AND password = ?',
        (username, hash_password(password))
    ).fetchone()
    
    if not user:
        return jsonify({'status': 'error', 'error': '用户名或密码错误'}), 401
    
    session['user_id'] = user['id']
    session['username'] = user['username']
    session['role'] = user['role']
    
    return jsonify({
        'status': 'success',
        'user': {
            'id': user['id'],
            'username': user['username'],
            'role': user['role']
        }
    })

@app.route('/api/auth/logout', methods=['POST'])
def api_logout():
    """用户登出"""
    session.clear()
    return jsonify({'status': 'success', 'message': '已退出登录'})

@app.route('/api/auth/current_user', methods=['GET'])
def api_current_user():
    """获取当前用户信息"""
    if 'user_id' not in session:
        return jsonify({'status': 'error', 'error': '未登录'}), 401
    
    return jsonify({
        'status': 'success',
        'user': {
            'id': session['user_id'],
            'username': session['username'],
            'role': session['role']
        }
    })

@app.route('/api/detect', methods=['POST'])
@login_required
def api_detect():
    """图片检测API"""
    try:
        if 'file' not in request.files:
            return jsonify({'status': 'error', 'error': '没有上传文件'}), 400
        
        file = request.files['file']
        conf_threshold = float(request.form.get('conf_threshold', 0.25))
        
        if file.filename == '':
            return jsonify({'status': 'error', 'error': '没有选择文件'}), 400
        
        # 安全获取文件名
        filename = secure_filename(file.filename)
        ext = filename.rsplit('.', 1)[-1].lower()
        
        if ext not in CONFIG['allowed_image_exts']:
            return jsonify({'status': 'error', 'error': '不支持的图片格式'}), 400
        
        # 检查文件大小
        file.seek(0, 2)
        size = file.tell()
        file.seek(0)
        
        if size > CONFIG['max_image_size']:
            return jsonify({'status': 'error', 'error': f'图片大小不能超过{CONFIG["max_image_size"]//1024//1024}MB'}), 400
        
        # 生成唯一ID
        file_id = str(uuid.uuid4())[:8]
        unique_filename = f"{file_id}_{filename}"
        
        # 保存上传文件
        upload_path = os.path.join(CONFIG['upload_folder'], unique_filename)
        file.save(upload_path)
        
        # 执行检测
        result = detector.detect_image(upload_path, conf_threshold)
        
        if 'error' in result:
            return jsonify({'status': 'error', 'error': result['error']}), 500
        
        detections = result['detections']
        inference_time = result['inference_time']
        
        # 读取并绘制结果
        img = cv2.imread(upload_path)
        if img is not None:
            # 绘制检测框
            img_result = draw_detections(img.copy(), detections)
            
            # 保存结果图
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_filename = f"result_{timestamp}_{file_id}.jpg"
            output_path = os.path.join(CONFIG['output_folder'], output_filename)
            cv2.imwrite(output_path, img_result)
            
            # 生成缩略图
            thumb_filename = f"thumb_{timestamp}_{file_id}.jpg"
            thumb_path = os.path.join(CONFIG['thumbnail_folder'], thumb_filename)
            thumb_img = cv2.resize(img_result, (300, 200))
            cv2.imwrite(thumb_path, thumb_img)
            
            # 保存记录
            record_id = save_detection_record(
                session['user_id'],
                filename,
                '/' + upload_path,
                '/' + output_path,
                detections,
                conf_threshold,
                inference_time
            )
            
            # 统计结果
            results_summary = {'ripe': 0, 'semi_ripe': 0, 'unripe': 0}
            for det in detections:
                if det['class'] == 'Ripe':
                    results_summary['ripe'] += 1
                elif det['class'] == 'Semi_Ripe':
                    results_summary['semi_ripe'] += 1
                else:
                    results_summary['unripe'] += 1
            
            return jsonify({
                'status': 'success',
                'record_id': record_id,
                'filename': filename,
                'total_detections': len(detections),
                'detections': detections,
                'results': results_summary,
                'inference_time': inference_time,
                'original_path': '/' + upload_path,
                'result_path': '/' + output_path,
                'thumbnail_path': '/' + thumb_path
            })
        else:
            return jsonify({'status': 'error', 'error': '无法读取图片'}), 500
            
    except Exception as e:
        logging.error(f"检测出错: {e}")
        return jsonify({'status': 'error', 'error': str(e)}), 500



@app.route('/api/detect/video', methods=['POST'])
@login_required
def api_detect_video():
    """视频检测API"""
    try:
        if 'file' not in request.files:
            return jsonify({'status': 'error', 'error': '没有上传文件'}), 400

        file = request.files['file']
        conf_threshold = float(request.form.get('conf_threshold', 0.25))
        sample_interval = int(request.form.get('sample_interval', 10))

        if file.filename == '':
            return jsonify({'status': 'error', 'error': '没有选择文件'}), 400

        filename = secure_filename(file.filename)
        ext = filename.rsplit('.', 1)[-1].lower()

        if ext not in CONFIG['allowed_video_exts']:
            return jsonify({'status': 'error', 'error': '不支持的视频格式'}), 400

        file.seek(0, 2)
        size = file.tell()
        file.seek(0)

        if size > CONFIG['max_video_size']:
            return jsonify({'status': 'error', 'error': f'视频大小不能超过{CONFIG["max_video_size"]//1024//1024}MB'}), 400

        file_id = str(uuid.uuid4())[:8]
        unique_filename = f"{file_id}_{filename}"
        upload_path = os.path.join(CONFIG['upload_folder'], unique_filename)
        file.save(upload_path)

        result = detector.detect_video(upload_path, conf_threshold, sample_interval)

        if 'error' in result:
            return jsonify({'status': 'error', 'error': result['error']}), 500

        results_summary = result.get('results', {})
        record_id = save_detection_record(
            session['user_id'],
            filename,
            '/' + upload_path,
            result.get('result_path', ''),
            result.get('detections', []),
            conf_threshold,
            result.get('inference_time', 0)
        )

        return jsonify({
            'status': 'success',
            'record_id': record_id,
            'filename': filename,
            'result_path': result.get('result_path'),
            'results': results_summary,
            'total_frames': result.get('total_frames'),
            'sampled_frames': result.get('sampled_frames'),
            'detections': result.get('detections', []),
            'inference_time': result.get('inference_time'),
        })

    except Exception as e:
        logging.error(f"视频检测出错: {e}")
        return jsonify({'status': 'error', 'error': str(e)}), 500

@app.route('/api/detection_history', methods=['GET'])
@login_required
def api_detection_history():
    """获取检测历史"""
    db = get_db()
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 12))
    offset = (page - 1) * per_page
    
    # 获取用户的历史记录
    records = db.execute('''
        SELECT * FROM detections 
        WHERE user_id = ? 
        ORDER BY created_at DESC 
        LIMIT ? OFFSET ?
    ''', (session['user_id'], per_page, offset)).fetchall()
    
    # 获取总数
    total = db.execute(
        'SELECT COUNT(*) FROM detections WHERE user_id = ?', 
        (session['user_id'],)
    ).fetchone()[0]
    
    return jsonify({
        'status': 'success',
        'records': [dict(r) for r in records],
        'total': total,
        'page': page,
        'per_page': per_page,
        'total_pages': (total + per_page - 1) // per_page
    })

@app.route('/api/detection/<int:record_id>', methods=['GET'])
@login_required
def api_detection_detail(record_id):
    """获取检测记录详情"""
    db = get_db()
    record = db.execute(
        'SELECT * FROM detections WHERE id = ? AND user_id = ?',
        (record_id, session['user_id'])
    ).fetchone()
    
    if not record:
        return jsonify({'status': 'error', 'error': '记录不存在'}), 404
    
    return jsonify({
        'status': 'success',
        'record': dict(record)
    })

@app.route('/api/detection/<int:record_id>', methods=['DELETE'])
@login_required
def api_detection_delete(record_id):
    """删除检测记录"""
    db = get_db()
    
    # 检查记录是否存在且属于当前用户
    record = db.execute(
        'SELECT * FROM detections WHERE id = ? AND user_id = ?',
        (record_id, session['user_id'])
    ).fetchone()
    
    if not record:
        return jsonify({'status': 'error', 'error': '记录不存在'}), 404
    
    # 删除记录
    db.execute('DELETE FROM detections WHERE id = ?', (record_id,))
    db.commit()
    
    return jsonify({'status': 'success', 'message': '记录已删除'})

@app.route('/api/detection/export', methods=['GET'])
@login_required
def api_detection_export():
    """导出检测记录"""
    export_format = request.args.get('format', 'csv')
    
    db = get_db()
    records = db.execute('''
        SELECT d.*, u.username 
        FROM detections d
        LEFT JOIN users u ON d.user_id = u.id
        WHERE d.user_id = ?
        ORDER BY d.created_at DESC
    ''', (session['user_id'],)).fetchall()
    
    if export_format == 'csv':
        # 生成CSV
        csv_lines = ['ID,用户名,文件名,检测数量,成熟,半成熟,未成熟,置信度阈值,推理时间,创建时间']
        
        for r in records:
            results = json.loads(r['results_summary']) if r['results_summary'] else {}
            csv_lines.append(f"{r['id']},{r['username']},{r['filename']},{r['detections_json']},{results.get('ripe',0)},{results.get('semi_ripe',0)},{results.get('unripe',0)},{r['conf_threshold']},{r['inference_time']},{r['created_at']}")
        
        csv_content = '\n'.join(csv_lines)
        
        from io import StringIO
        output = StringIO()
        output.write(csv_content)
        output.seek(0)
        
        return send_file(
            output,
            mimetype='text/csv',
            as_attachment=True,
            download_name=f'detections_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        )
    
    elif export_format == 'json':
        return jsonify({
            'status': 'success',
            'records': [dict(r) for r in records]
        })

    elif export_format == 'report':
        # 生成 DOCX 检测报告
        from docx import Document
        from docx.shared import Pt, RGBColor, Cm
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        
        doc = Document()
        for section in doc.sections:
            section.top_margin = Cm(2)
            section.bottom_margin = Cm(2)
            section.left_margin = Cm(2.5)
            section.right_margin = Cm(2.5)

        # 标题
        title = doc.add_heading('🍍 菠萝成熟度检测报告', level=1)
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # 基本信息
        doc.add_paragraph(f'导出时间：{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
        doc.add_paragraph(f'操作用户：{session["username"]}')
        doc.add_paragraph(f'记录总数：{len(records)} 条')

        # 汇总统计
        doc.add_heading('检测汇总', level=2)
        total_ripe = 0; total_semi = 0; total_unripe = 0
        for r in records:
            rs = json.loads(r['results_summary']) if r['results_summary'] else {}
            total_ripe += rs.get('ripe', 0)
            total_semi += rs.get('semi_ripe', 0)
            total_unripe += rs.get('unripe', 0)

        doc.add_paragraph(f'成熟（🟢Ripe）：{total_ripe} 个')
        doc.add_paragraph(f'半成熟（🟠Semi-Ripe）：{total_semi} 个')
        doc.add_paragraph(f'未成熟（🔴Unripe）：{total_unripe} 个')
        doc.add_paragraph(f'共计：{total_ripe + total_semi + total_unripe} 个菠萝')

        # 记录明细表
        doc.add_heading('检测明细', level=2)
        tbl = doc.add_table(rows=1, cols=6)
        tbl.style = 'Table Grid'
        hdr = tbl.rows[0].cells
        for i, h in enumerate(['序号', '文件名', '成熟', '半成熟', '未成熟', '检测时间']):
            hdr[i].text = h
            hdr[i].paragraphs[0].runs[0].bold = True

        for idx, r in enumerate(records):
            rs = json.loads(r['results_summary']) if r['results_summary'] else {}
            row = tbl.add_row().cells
            row[0].text = str(idx + 1)
            row[1].text = r['filename'] or ''
            row[2].text = str(rs.get('ripe', 0))
            row[3].text = str(rs.get('semi_ripe', 0))
            row[4].text = str(rs.get('unripe', 0))
            row[5].text = str(r['created_at'] or '')

        # 保存
        from io import BytesIO
        buf = BytesIO()
        doc.save(buf)
        buf.seek(0)
        return send_file(buf, mimetype='application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                        as_attachment=True, download_name=f'检测报告_{datetime.now().strftime("%Y%m%d_%H%M%S")}.docx')

    return jsonify({'status': 'error', 'error': '不支持的格式'}), 400

@app.route('/api/model/status', methods=['GET'])
def api_model_status():
    """获取模型状态"""
    if detector and detector.model:
        return jsonify({
            'status': 'success',
            'loaded': True,
            'model_path': DETECTOR_CONFIG['model_path'],
            'classes': DETECTOR_CONFIG['classes'],
            'class_names_cn': DETECTOR_CONFIG['class_names_cn']
        })
    else:
        return jsonify({
            'status': 'success',
            'loaded': False
        })

@app.route('/api/stats', methods=['GET'])
@login_required
def api_stats():
    """获取用户统计信息"""
    db = get_db()
    
    # 总检测数
    total = db.execute(
        'SELECT COUNT(*) FROM detections WHERE user_id = ?',
        (session['user_id'],)
    ).fetchone()[0]
    
    # 今日检测数
    today = datetime.now().date()
    today_count = db.execute('''
        SELECT COUNT(*) FROM detections 
        WHERE user_id = ? AND date(created_at) = date(?)
    ''', (session['user_id'], today)).fetchone()[0]
    
    # 各类别统计
    records = db.execute(
        'SELECT results_summary FROM detections WHERE user_id = ?',
        (session['user_id'],)
    ).fetchall()
    
    ripe_total = semi_ripe_total = unripe_total = 0
    for r in records:
        if r['results_summary']:
            results = json.loads(r['results_summary'])
            ripe_total += results.get('ripe', 0)
            semi_ripe_total += results.get('semi_ripe', 0)
            unripe_total += results.get('unripe', 0)
    
    return jsonify({
        'status': 'success',
        'stats': {
            'total': total,
            'today': today_count,
            'ripe': ripe_total,
            'semi_ripe': semi_ripe_total,
            'unripe': unripe_total
        }
    })

# ============ 初始化 ============
def initialize_detector():
    """初始化检测器"""
    global detector
    detector = PineappleDetector(DETECTOR_CONFIG)

if __name__ == '__main__':
    # 确保目录存在
    ensure_dirs()
    
    # 初始化数据库
    with app.app_context():
        init_db()
    
    # 初始化检测器
    initialize_detector()
    
    print("=" * 60)
    print("🍍 菠萝成熟度检测系统 - Web完整版")
    print("=" * 60)
    print("📦 模型: YOLOv8n (mAP@0.5 = 92.2%)")
    print("🌐 主页: http://localhost:5000/")
    print("📤 上传: http://localhost:5000/upload")
    print("📖 帮助: http://localhost:5000/help")
    print("=" * 60)
    print("👤 默认管理员: admin / admin123")
    print("=" * 60)
    
    app.run(host='0.0.0.0', port=5000, debug=True)

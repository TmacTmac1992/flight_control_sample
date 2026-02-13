#!/usr/bin/env python3
"""
云端Flask服务器 - 接收图像、VLM推理、回调结果
端口分配：
- 8000: 无人机通信（图像上传）
- 8080: Web界面（用户交互）
"""
import asyncio
import base64
import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import aiohttp
import sys
import os

from flask import Flask, request, jsonify, render_template_string, send_from_directory
from vlm_inference import infer_single_frame, load_env
from analyze_drone_motion import request_text_control


from collections import OrderedDict

# 全局存储（优化版本）
class ImageCache:
    """优化的图像缓存，直接存储二进制数据"""
    def __init__(self, max_size=30):
        self.cache = OrderedDict()
        self.max_size = max_size
    
    def get(self, key):
        if key in self.cache:
            # 移动到最后（最近使用）
            self.cache.move_to_end(key)
            return self.cache[key]
        return None
    
    def put(self, key, image_b64):
        """存储base64图像，转换为二进制以减少内存占用"""
        if key in self.cache:
            self.cache.move_to_end(key)
        else:
            if len(self.cache) >= self.max_size:
                self.cache.popitem(last=False)
        
        # 将base64转换为二进制存储，节省内存
        try:
            image_data = base64.b64decode(image_b64)
            self.cache[key] = image_data
        except:
            # 如果解码失败，直接存储原始数据
            self.cache[key] = image_b64
    
    def get_base64(self, key):
        """获取base64格式的图像"""
        image_data = self.get(key)
        if image_data is None:
            return None
        
        if isinstance(image_data, str):
            # 已经是base64字符串
            return image_data
        else:
            # 二进制数据，转换为base64
            return base64.b64encode(image_data).decode("utf-8")
    
    def keys(self):
        return list(self.cache.keys())
    
    def items(self):
        return list(self.cache.items())
    
    def __getitem__(self, key):
        return self.get(key)
    
    def __setitem__(self, key, value):
        self.put(key, value)
    
    def __contains__(self, key):
        return key in self.cache
    
    def __len__(self):
        return len(self.cache)
    
    def clear(self):
        self.cache.clear()

class LRUCache:
    """通用LRU缓存"""
    def __init__(self, max_size=50):
        self.cache = OrderedDict()
        self.max_size = max_size
    
    def get(self, key):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        return None
    
    def put(self, key, value):
        if key in self.cache:
            self.cache.move_to_end(key)
        else:
            if len(self.cache) >= self.max_size:
                self.cache.popitem(last=False)
        self.cache[key] = value
    
    def get_base64(self, key):
        """为兼容性提供的方法"""
        value = self.get(key)
        if isinstance(value, (bytes, bytearray)):
            return base64.b64encode(value).decode('utf-8')
        return value
    
    def keys(self):
        return list(self.cache.keys())
    
    def items(self):
        return list(self.cache.items())
    
    def __getitem__(self, key):
        return self.get(key)
    
    def __setitem__(self, key, value):
        self.put(key, value)
    
    def __contains__(self, key):
        return key in self.cache
    
    def __len__(self):
        return len(self.cache)
    
    def clear(self):
        self.cache.clear()

# 性能监控
class PerformanceMonitor:
    """性能监控器"""
    def __init__(self):
        self.stats = {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'avg_inference_time': 0.0,
            'total_inference_time': 0.0,
            'cache_hits': 0,
            'cache_misses': 0
        }
    
    def record_request(self, success: bool, inference_time: float = 0):
        """记录请求结果"""
        self.stats['total_requests'] += 1
        if success:
            self.stats['successful_requests'] += 1
            if inference_time > 0:
                self.stats['total_inference_time'] += inference_time
                self.stats['avg_inference_time'] = self.stats['total_inference_time'] / self.stats['successful_requests']
        else:
            self.stats['failed_requests'] += 1
    
    def record_cache_hit(self):
        self.stats['cache_hits'] += 1
    
    def record_cache_miss(self):
        self.stats['cache_misses'] += 1
    
    def get_stats(self):
        return self.stats.copy()

# 优化存储
image_store = ImageCache(max_size=30)  # 优化的图像缓存
result_store = LRUCache(max_size=100)  # 结果缓存
session_images = {}  # 会话图像列表
perf_monitor = PerformanceMonitor()  # 性能监控器

# 优化存储
image_store = LRUCache(max_size=30)  # 限制最多30张图像
result_store = LRUCache(max_size=100)  # 限制最多100个结果
session_images = {}  # 会话图像列表

# 持续推理状态管理
continuous_inference = {
    'active': False,
    'prompt': None,
    'last_inference_time': 0,
    'inference_interval': 1.0,  # 推理间隔秒数
    'thread': None
}


async def infer_image_with_text_async(image_path: Path, text_input: str, timeout: int = 20) -> Optional[Dict[str, Any]]:
    """异步图像+文本的VLM推理"""
    load_env()
    
    api_key = os.getenv("ARK_API_KEY")
    base_url = os.getenv("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
    model = os.getenv("ARK_MODEL", "doubao-seed-1-8-251228")
    
    if not api_key:
        print("错误: 未设置ARK_API_KEY", file=sys.stderr)
        return None
    
    # 构建图像URL - 直接从文件读取，避免重复编码
    image_data = image_path.read_bytes()
    image_b64 = base64.b64encode(image_data).decode("utf-8")
    image_url = f"data:image/png;base64,{image_b64}"
    
    # 构建消息
    messages = [
        {"role": "system", "content": "你是无人机飞控助手。基于图像内容和用户文本指令，给出下一秒飞控建议。只输出JSON，包含：t（时刻），v_mps（速度），yaw_rate_dps（偏航角速度），pitch_deg（俯仰角），stabilization（稳定建议）。"},
        {"role": "user", "content": [
            {"type": "text", "text": text_input},
            {"type": "image_url", "image_url": {"url": image_url}}
        ]}
    ]
    
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 256,
        "temperature": 0.3,
        "stream": False,
    }
    
    # 使用aiohttp发送异步请求
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
            async with session.post(url, json=payload, headers=headers) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    print(f"VLM推理失败: HTTP {resp.status}", file=sys.stderr)
                    print(error_text, file=sys.stderr)
                    return None
                
                body = await resp.text()
                
    except asyncio.TimeoutError:
        print(f"VLM推理超时: {timeout}秒", file=sys.stderr)
        return None
    except Exception as e:
        print(f"VLM推理异常: {e}", file=sys.stderr)
        return None
    
    # 解析响应
    try:
        response_json = json.loads(body)
        choices = response_json.get("choices", [])
        if choices and len(choices) > 0:
            message = choices[0].get("message", {})
            content = message.get("content", "")
            if content:
                try:
                    result = json.loads(content)
                    return result
                except json.JSONDecodeError:
                    return {"raw_response": content}
        
        print("VLM未返回有效输出", file=sys.stderr)
        return None
    except json.JSONDecodeError:
        print("VLM响应JSON解析失败", file=sys.stderr)
        return None


def infer_image_with_text(image_path: Path, text_input: str) -> Optional[Dict[str, Any]]:
    """同步包装器 - 图像+文本的VLM推理"""
    try:
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # 如果已经在事件循环中，创建新的任务
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, infer_image_with_text_async(image_path, text_input))
                    return future.result()
            else:
                return asyncio.run(infer_image_with_text_async(image_path, text_input))
        except RuntimeError:
            # 如果没有事件循环，创建一个新的
            return asyncio.run(infer_image_with_text_async(image_path, text_input))
    except Exception as e:
        print(f"VLM推理包装器异常: {e}", file=sys.stderr)
        return None

# 无人机通信服务器 (8000端口)
drone_app = Flask("drone")

@drone_app.route('/upload', methods=['POST'])
def drone_upload_image():
    """接收图像上传并实时推理"""
    try:
        data = request.get_json()
        
        if not data or 'image' not in data:
            return jsonify({'error': '缺少image字段'}), 400
        
        image_b64 = data['image']
        callback_url = data.get('callback_url')
        session_id = data.get('session_id', 'default')
        timestamp = data.get('timestamp', datetime.now().isoformat())
        
        # 存储图像到优化的缓存
        image_store.put(timestamp, image_b64)
        
        # 添加到会话
        if session_id not in session_images:
            session_images[session_id] = []
        session_images[session_id].append(timestamp)
        
        print(f"接收图像: {timestamp}, 会话: {session_id}")
        
        # 如果持续推理处于激活状态，立即进行VLM推理
        if continuous_inference['active'] and continuous_inference['prompt']:
            print(f"开始实时VLM推理: {timestamp}")
            
            def async_inference():
                try:
                    # 直接从缓存获取图像数据
                    image_data = image_store.get(timestamp)
                    if image_data is None:
                        print(f"实时推理图像数据不存在: {timestamp}")
                        return
                    
                    # 如果是base64字符串，先解码
                    if isinstance(image_data, str):
                        image_data = base64.b64decode(image_data)
                    
                    temp_path = Path(f"temp_realtime_{timestamp.replace(':', '-')}.png")
                    temp_path.write_bytes(image_data)
                    
                    # 进行VLM推理
                    inference_start_time = time.time()
                    result = infer_image_with_text(temp_path, continuous_inference['prompt'])
                    inference_end_time = time.time()
                    
                    # 清理临时文件
                    temp_path.unlink(missing_ok=True)
                    
                    # 存储推理结果
                    result_with_metrics = {
                        'data': result,
                        'timestamp': timestamp,
                        'prompt': continuous_inference['prompt'],
                        'inference_time': (inference_end_time - inference_start_time) * 1000,
                        'capture_time': None,
                        'vlm_time': (inference_end_time - inference_start_time) * 1000
                    }
                    
                    result_store[f"realtime_{inference_end_time}"] = result_with_metrics
                    print(f"实时VLM推理完成: {timestamp} -> {result}")
                    
                    # 如果有回调URL，发送结果
                    if callback_url:
                        try:
                            callback_data = {
                                'timestamp': timestamp,
                                'result': result,
                                'inference_time': result_with_metrics['inference_time']
                            }
                            req = Request(callback_url, data=json.dumps(callback_data).encode(), headers={'Content-Type': 'application/json'})
                            urlopen(req, timeout=5)
                            print(f"推理结果已回调: {callback_url}")
                        except Exception as callback_e:
                            print(f"回调失败: {callback_e}")
                            
                except Exception as e:
                    print(f"实时VLM推理失败: {e}")
            
            # 在新线程中执行推理，避免阻塞上传响应
            inference_thread = threading.Thread(target=async_inference)
            inference_thread.daemon = True
            inference_thread.start()
            
            return jsonify({
                'status': 'success',
                'timestamp': timestamp,
                'message': '图像已接收，实时推理中...'
            })
        else:
            # 没有激活持续推理，仅存储图像
            return jsonify({
                'status': 'success',
                'timestamp': timestamp,
                'message': '图像已接收，等待持续推理激活...'
            })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@drone_app.route('/upload_three_cameras', methods=['POST'])
def drone_upload_three_cameras():
    """接收三路摄像头图像上传"""
    try:
        data = request.get_json()
        
        # 验证必要字段
        required_fields = ['main_image', 'camera_up_image', 'camera_down_image']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'缺少{field}字段'}), 400
        
        main_image_b64 = data['main_image']
        camera_up_image_b64 = data['camera_up_image']
        camera_down_image_b64 = data['camera_down_image']
        
        callback_url = data.get('callback_url')
        session_id = data.get('session_id', 'default')
        timestamp = data.get('timestamp', datetime.now().isoformat())
        
        # 存储三路图像到优化的缓存
        image_store.put(f"{timestamp}_main", main_image_b64)
        image_store.put(f"{timestamp}_camera_up", camera_up_image_b64)
        image_store.put(f"{timestamp}_camera_down", camera_down_image_b64)
        
        # 添加到会话
        if session_id not in session_images:
            session_images[session_id] = []
        session_images[session_id].append(timestamp)
        
        print(f"接收三路图像: {timestamp}, 会话: {session_id}")
        print(f"  主摄像头: {len(main_image_b64)} 字节")
        print(f"  上摄像头: {len(camera_up_image_b64)} 字节")
        print(f"  下摄像头: {len(camera_down_image_b64)} 字节")
        
        # 如果持续推理处于激活状态，立即对主摄像头图像进行VLM推理
        if continuous_inference['active'] and continuous_inference['prompt']:
            print(f"开始对三路图像的主摄像头进行实时VLM推理: {timestamp}")
            
            def async_inference():
                try:
                    # 获取主摄像头图像数据进行推理
                    main_image_data = image_store.get(f"{timestamp}_main")
                    if main_image_data is None:
                        print(f"实时推理主摄像头图像数据不存在: {timestamp}")
                        return
                    
                    # 如果是base64字符串，先解码
                    if isinstance(main_image_data, str):
                        main_image_data = base64.b64decode(main_image_data)
                    
                    temp_path = Path(f"temp_realtime_three_{timestamp.replace(':', '-')}.png")
                    temp_path.write_bytes(main_image_data)
                    
                    # 进行VLM推理
                    inference_start_time = time.time()
                    result = infer_image_with_text(temp_path, continuous_inference['prompt'])
                    inference_end_time = time.time()
                    
                    # 清理临时文件
                    temp_path.unlink(missing_ok=True)
                    
                    # 存储推理结果
                    result_with_metrics = {
                        'data': result,
                        'timestamp': timestamp,
                        'prompt': continuous_inference['prompt'],
                        'inference_time': (inference_end_time - inference_start_time) * 1000,
                        'capture_time': None,
                        'vlm_time': (inference_end_time - inference_start_time) * 1000
                    }
                    
                    result_store[f"realtime_{inference_end_time}"] = result_with_metrics
                    print(f"三路图像实时VLM推理完成: {timestamp} -> {result}")
                    
                    # 如果有回调URL，发送结果
                    if callback_url:
                        try:
                            callback_data = {
                                'timestamp': timestamp,
                                'result': result,
                                'inference_time': result_with_metrics['inference_time']
                            }
                            req = Request(callback_url, data=json.dumps(callback_data).encode(), headers={'Content-Type': 'application/json'})
                            urlopen(req, timeout=5)
                            print(f"推理结果已回调: {callback_url}")
                        except Exception as callback_e:
                            print(f"回调失败: {callback_e}")
                            
                except Exception as e:
                    print(f"实时VLM推理失败: {e}")
            
            # 在新线程中执行推理，避免阻塞上传响应
            inference_thread = threading.Thread(target=async_inference)
            inference_thread.daemon = True
            inference_thread.start()
            
            return jsonify({
                'status': 'success',
                'timestamp': timestamp,
                'message': '三路图像已接收，主摄像头实时推理中...'
            })
        else:
            # 没有激活持续推理，仅存储图像
            return jsonify({
                'status': 'success',
                'timestamp': timestamp,
                'message': '三路图像已接收，等待持续推理激活...'
            })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@drone_app.route('/callback', methods=['POST'])
def drone_callback_result():
    """接收推理结果回调（用于客户端接收端）"""
    try:
        data = request.get_json()
        timestamp = data.get('timestamp')
        result = data.get('result')
        
        result_store[timestamp] = result
        print(f"接收回调结果: {timestamp}")
        
        return jsonify({'status': 'success'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@drone_app.route('/status')
def drone_status():
    """系统状态"""
    return jsonify({
        'images': len(image_store),
        'results': len(result_store),
        'sessions': len(session_images),
        'image_keys': list(image_store.keys())[-10:],  # 显示最近10个键名
        'timestamp': datetime.now().isoformat()
    })


@drone_app.route('/clear', methods=['POST'])
def drone_clear_data():
    """清理数据"""
    global image_store, result_store, session_images
    image_store.clear()
    result_store.clear()
    session_images.clear()
    
    # 清理临时文件
    for temp_file in Path('.').glob('temp_*.png'):
        temp_file.unlink(missing_ok=True)
    
    return jsonify({'status': 'cleared'})


# Web界面服务器 (8080端口)
web_app = Flask("web")

@web_app.route('/')
@web_app.route('/index.html')
def index_page():
    """主页面"""
    try:
        with open('index.html', 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return "index.html not found", 404


@web_app.route('/cliff-video/<path:filename>')
def cliff_video_files(filename):
    """提供cliff-video目录的静态文件"""
    from flask import send_from_directory
    try:
        return send_from_directory('cliff-video', filename)
    except Exception as e:
        return f"File not found: {filename}", 404


@web_app.route('/api/text', methods=['POST'])
def api_text():
    """文本指令处理API"""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({'error': '文本内容为空'}), 400
        
        import time
        start_time = time.time()
        
        # 获取最新的图像进行VLM推理
        result = None
        vlm_time = None
        
        # 明确只使用最新的一帧图像进行VLM推理
        if image_store:
            # 过滤出主摄像头图像（带 _main 后缀的）
            main_images = [k for k in image_store.keys() if k.endswith('_main')]
            if main_images:
                latest_timestamp = max(main_images)
                
                try:
                    # 直接从缓存获取图像数据，避免重复base64解码
                    image_data = image_store.get(latest_timestamp)
                    if image_data is None:
                        print(f"图像数据不存在: {latest_timestamp}")
                        result = f"图像数据不存在: {latest_timestamp}"
                        vlm_time = int((time.time() - start_time) * 1000)
                        return jsonify({
                            'text': text,
                            'result': result,
                            'vlm_time': vlm_time
                        })
                    
                    # 如果是base64字符串，先解码
                    if isinstance(image_data, str):
                        image_data = base64.b64decode(image_data)
                    
                    temp_path = Path(f"temp_web_{latest_timestamp.replace(':', '-')}.png")
                    temp_path.write_bytes(image_data)
                    
                    # 使用单帧图像进行VLM推理（图像+文本）
                    result = infer_image_with_text(temp_path, text)
                    
                    # 清理临时文件
                    temp_path.unlink(missing_ok=True)
                    
                    vlm_time = int((time.time() - start_time) * 1000)
                    print(f"Web单帧文本推理完成: {text} -> {result}")
                    
                except Exception as e:
                    print(f"VLM推理失败: {e}")
                    result = f"VLM推理失败: {str(e)}"
        
        # 如果没有图像或推理失败，返回文本回复
        if result is None:
            result = f"文本处理完成（暂无图像）: {text}"
            vlm_time = int((time.time() - start_time) * 1000)
        
        return jsonify({
            'text': text,
            'result': result,
            'vlm_time': vlm_time
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@web_app.route('/api/continuous/start', methods=['POST'])
def api_continuous_start():
    """启动实时推理模式"""
    try:
        data = request.get_json()
        prompt = data.get('prompt', '').strip()
        interval = data.get('interval', 1.0)
        
        if not prompt:
            return jsonify({'error': '推理prompt不能为空'}), 400
        
        if continuous_inference['active']:
            return jsonify({'error': '实时推理已在运行中'}), 400
        
        # 设置实时推理状态
        continuous_inference['active'] = True
        continuous_inference['prompt'] = prompt
        continuous_inference['inference_interval'] = interval
        continuous_inference['last_inference_time'] = 0
        
        print(f"实时推理模式已启动，prompt: {prompt}")
        print("后续上传的图像将立即进行VLM推理")
        
        return jsonify({
            'status': 'success',
            'message': f'实时推理已启动，prompt: {prompt}。后续图像将立即推理。'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@web_app.route('/api/continuous/stop', methods=['POST'])
def api_continuous_stop():
    """停止持续推理"""
    try:
        if not continuous_inference['active']:
            return jsonify({'error': '持续推理未在运行'}), 400
        
        # 停止持续推理
        continuous_inference['active'] = False
        continuous_inference['prompt'] = None
        continuous_inference['thread'] = None
        continuous_inference['processed_images'] = set()  # 清空已处理图像记录
        
        return jsonify({
            'status': 'success',
            'message': '持续推理已停止'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@web_app.route('/api/continuous/status')
def api_continuous_status():
    """获取实时推理状态"""
    return jsonify({
        'active': continuous_inference['active'],
        'prompt': continuous_inference['prompt'],
        'interval': continuous_inference['inference_interval'],
        'last_inference_time': continuous_inference['last_inference_time'],
        'latest_result_count': len([k for k in result_store.keys() if k.startswith('realtime_')])
    })


@web_app.route('/api/continuous/results')
def api_continuous_results():
    """获取实时推理结果"""
    try:
        # 获取最近的实时推理结果
        realtime_results = [(k, v) for k, v in result_store.items() if k.startswith('realtime_')]
        realtime_results.sort(key=lambda x: x[0], reverse=True)
        
        # 返回最近20个结果
        latest_results = realtime_results[:20]
        
        return jsonify({
            'results': [
                {'timestamp': k, 'data': v} for k, v in latest_results
            ],
            'total_count': len(realtime_results)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@web_app.route('/api/voice/stream', methods=['POST'])
def api_voice_stream():
    """语音流式识别API"""
    try:
        data = request.get_json()
        audio_base64 = data.get('audio_base64', '')
        mime_type = data.get('mime_type', 'audio/webm')
        
        if not audio_base64:
            return jsonify({'error': '音频数据为空'}), 400
        
        # 模拟语音识别 + 真正的VLM推理
        def generate():
            import time
            import json
            import threading
            
            start_time = time.time()
            
            # 模拟语音识别过程
            yield f"event: transcript\n\n"
            yield f"data: {json.dumps({'text': '识别中...'})}\n\n"
            
            time.sleep(0.5)
            yield f"event: transcript\n\n"
            yield f"data: {json.dumps({'text': '语音识别中'})}\n\n"
            
            time.sleep(0.5)
            # 模拟识别出的文本（实际应该调用ASR）
            recognized_text = "向前飞行避开障碍物"
            yield f"event: transcript\n\n"
            yield f"data: {json.dumps({'text': recognized_text})}\n\n"
            
            # 进行VLM推理
            vlm_result = None
            vlm_time = None
            
            try:
                if image_store:
                    # 获取最新的主摄像头图像（明确只使用单帧）
                    latest_timestamp = max(image_store.keys())
                    if not latest_timestamp.endswith(('_camera_up', '_camera_down')):
                        # 直接从缓存获取图像数据
                        image_data = image_store.get(latest_timestamp)
                        if image_data is not None:
                            # 如果是base64字符串，先解码
                            if isinstance(image_data, str):
                                image_data = base64.b64decode(image_data)
                            
                            temp_path = Path(f"temp_voice_{latest_timestamp.replace(':', '-')}.png")
                            temp_path.write_bytes(image_data)
                            
                            # 使用单帧图像进行VLM推理（图像+文本）
                            vlm_result = infer_image_with_text(temp_path, recognized_text)
                            
                            # 清理临时文件
                            temp_path.unlink(missing_ok=True)
                        else:
                            print(f"语音推理图像数据不存在: {latest_timestamp}")
                            vlm_result = f"图像数据不存在: {latest_timestamp}"
                            vlm_time = int((time.time() - start_time) * 1000)
                        
                        vlm_time = int((time.time() - start_time) * 1000)
                        print(f"Web单帧语音VLM推理完成: {recognized_text} -> {vlm_result}")
                else:
                    vlm_result = f"语音指令处理完成（暂无图像）: {recognized_text}"
                    vlm_time = int((time.time() - start_time) * 1000)
                    
            except Exception as e:
                print(f"语音VLM推理失败: {e}")
                vlm_result = f"VLM推理失败: {str(e)}"
                vlm_time = int((time.time() - start_time) * 1000)
            
            time.sleep(0.3)
            asr_time = int((time.time() - start_time) * 1000)
            
            yield f"event: result\n\n"
            yield f"data: {json.dumps({'text': recognized_text, 'result': vlm_result, 'asr_time': asr_time, 'vlm_time': vlm_time})}\n\n"
        
        from flask import Response
        return Response(generate(), mimetype='text/plain')
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@web_app.route('/api/latest_images')
def api_latest_images():
    """获取最新的图像数据"""
    try:
        # 获取最新的主摄像头图像
        main_images = [k for k in image_store.keys() if not k.endswith(('_camera_up', '_camera_down'))]
        latest_main = max(main_images) if main_images else None
        
        # 获取最新的上摄像头图像
        up_images = [k for k in image_store.keys() if k.endswith('_camera_up')]
        latest_up = max(up_images) if up_images else None
        
        # 获取最新的下摄像头图像
        down_images = [k for k in image_store.keys() if k.endswith('_camera_down')]
        latest_down = max(down_images) if down_images else None
        
        result = {
            'main_image': None,
            'up_image': None,
            'down_image': None,
            'timestamp': None
        }
        
        if latest_main:
            result['main_image'] = image_store.get_base64(latest_main)
            result['timestamp'] = latest_main
            
        if latest_up:
            result['up_image'] = image_store.get_base64(latest_up)
            
        if latest_down:
            result['down_image'] = image_store.get_base64(latest_down)
            
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@web_app.route('/status')
def web_status():
    """Web端系统状态"""
    return jsonify({
        'images': len(image_store),
        'results': len(result_store),
        'sessions': len(session_images),
        'timestamp': datetime.now().isoformat()
    })


@web_app.route('/api/performance')
def api_performance():
    """性能监控API"""
    return jsonify(perf_monitor.get_stats())


if __name__ == '__main__':
    import ssl
    
    print("启动无人机飞控助手系统...")
    print("端口分配:")
    print("- 8000: 无人机通信 (drone_client图像上传) - HTTP")
    print("- 8080: Web界面 (用户操作界面) - HTTP")
    
    # 启动无人机通信服务器 (8000端口 - HTTP，保持兼容)
    drone_thread = threading.Thread(target=lambda: drone_app.run(host='0.0.0.0', port=8000, debug=False))
    drone_thread.daemon = True
    drone_thread.start()

    # 启动Web界面服务器 (8080端口 - HTTP)
    web_thread = threading.Thread(target=lambda: web_app.run(host='0.0.0.0', port=8080, debug=False))
    web_thread.daemon = True
    web_thread.start()
    
    # 获取本机IP地址
    import socket
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    
    print("\n服务器已启动:")
    print(f"- 无人机通信服务: http://localhost:8000 (drone_client使用)")
    print(f"- Web用户界面: http://localhost:8080")
    print(f"\n远程访问地址:")
    print(f"- 无人机通信服务: http://{local_ip}:8000")
    print(f"- Web用户界面: http://{local_ip}:8080")
    print("\n访问 Web界面使用完整功能（包括语音）！")
    
    try:
        # 主线程等待
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n系统已停止")
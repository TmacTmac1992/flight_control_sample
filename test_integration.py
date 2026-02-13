#!/usr/bin/env python3
"""
端到端测试脚本
"""
import base64
import json
import time
import requests
import threading
from pathlib import Path


def callback_server():
    """简单的回调接收服务器"""
    from http.server import HTTPServer, BaseHTTPRequestHandler
    
    class CallbackHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path == '/callback':
                content_length = int(self.headers['Content-Length'])
                post_data = self.rfile.read(content_length)
                data = json.loads(post_data.decode())
                
                print(f"\\n📥 收到推理结果:")
                print(f"   时间戳: {data.get('timestamp')}")
                result = data.get('result', {})
                if isinstance(result, dict):
                    print(f"   速度: {result.get('v_mps', 'N/A')} m/s")
                    print(f"   偏航: {result.get('yaw_rate_dps', 'N/A')} 度/秒")
                    print(f"   俯仰: {result.get('pitch_deg', 'N/A')} 度")
                    print(f"   建议: {result.get('stabilization', 'N/A')}")
                
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(b'{"status": "success"}')
            else:
                self.send_response(404)
                self.end_headers()
        
        def log_message(self, format, *args):
            pass  # 禁用日志
    
    server = HTTPServer(('localhost', 8001), CallbackHandler)
    print("回调服务器启动: http://localhost:8001")
    server.serve_forever()


def test_upload(image_path: Path):
    """测试图像上传"""
    print(f"\\n📤 上传测试图像: {image_path.name}")
    
    # 读取图像
    image_data = image_path.read_bytes()
    image_b64 = base64.b64encode(image_data).decode()
    
    # 构建请求
    payload = {
        'image': image_b64,
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'session_id': 'test_session',
        'callback_url': 'http://localhost:8001/callback'
    }
    
    # 发送请求
    response = requests.post('http://localhost:8000/upload', json=payload)
    print(f"   状态码: {response.status_code}")
    print(f"   响应: {response.json()}")
    
    return response.status_code == 200


def main():
    print("🚀 开始端到端测试")
    
    # 启动回调服务器
    callback_thread = threading.Thread(target=callback_server, daemon=True)
    callback_thread.start()
    
    time.sleep(1)  # 等待回调服务器启动
    
    # 等待云端服务器启动
    print("🔄 等待云端服务器...")
    for i in range(10):
        try:
            response = requests.get('http://localhost:8000/status')
            if response.status_code == 200:
                print("✅ 云端服务器已就绪")
                break
        except:
            pass
        time.sleep(1)
    else:
        print("❌ 云端服务器未启动")
        return
    
    # 测试图像上传
    image_dir = Path('cliff-video/frames')
    test_images = list(image_dir.glob('frame_00000*.png'))[:3]
    
    for image_path in test_images:
        success = test_upload(image_path)
        if not success:
            print(f"❌ 上传失败: {image_path}")
            continue
        
        print("⏳ 等待推理完成...")
        time.sleep(8)  # 等待推理和回调
    
    print("\\n📊 测试完成")
    
    # 检查云端状态
    try:
        response = requests.get('http://localhost:8000/status')
        if response.status_code == 200:
            status = response.json()
            print(f"   接收图像: {status['images']}")
            print(f"   推理结果: {status['results']}")
            print(f"   活跃会话: {status['sessions']}")
    except:
        pass
    
    print("\\n🌐 访问监控页面: http://localhost:8080")
    print("   可以看到图像和推理结果的实时显示")


if __name__ == '__main__':
    main()
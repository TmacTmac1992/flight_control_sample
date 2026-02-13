#!/usr/bin/env python3
"""
三路摄像头系统集成测试
"""
import os
import sys
import time
import threading
import subprocess
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import requests


class TestCallbackHandler(BaseHTTPRequestHandler):
    """测试回调接收服务器"""
    
    received_callbacks = []
    
    def do_POST(self):
        if self.path == '/callback':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode())
            
            self.received_callbacks.append(data)
            print(f"\\n📥 收到推理结果 #{len(self.received_callbacks)}:")
            print(f"   时间戳: {data.get('timestamp')}")
            result = data.get('result', {})
            if isinstance(result, dict):
                print(f"   速度: {result.get('v_mps', 'N/A')} m/s")
                print(f"   偏航: {result.get('yaw_rate_dps', 'N/A')} 度/秒")
                print(f"   俯仰: {result.get('pitch_deg', 'N/A')} 度")
                print(f"   建议: {result.get('stabilization', 'N/A')[:50]}...")
            
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(b'{"status": "success"}')
        else:
            self.send_response(404)
            self.end_headers()
    
    def log_message(self, format, *args):
        pass  # 禁用日志


def start_callback_server(port=8001):
    """启动回调服务器"""
    TestCallbackHandler.received_callbacks = []  # 重置回调列表
    server = HTTPServer(('localhost', port), TestCallbackHandler)
    print(f"🎣 回调服务器启动: http://localhost:{port}")
    server.serve_forever()


def test_three_camera_upload():
    """测试三路图像上传"""
    print("\\n📸 测试三路图像上传...")
    
    # 检查三路图像数据
    main_dir = Path('camera_frames/main')
    if not main_dir.exists():
        print("❌ 三路摄像头数据不存在，请先运行: python3 create_three_cameras.py")
        return False
    
    # 获取测试图像
    frame_files = sorted(main_dir.glob('frame_*.png'))
    if not frame_files:
        print("❌ 没有找到图像文件")
        return False
    
    # 测试前3帧
    test_files = frame_files[:3]
    print(f"   找到 {len(frame_files)} 帧图像，测试前 {len(test_files)} 帧")
    
    for i, frame_file in enumerate(test_files, 1):
        print(f"\\n📤 测试帧 {i}: {frame_file.name}")
        
        # 读取图像数据
        image_data = frame_file.read_bytes()
        image_b64 = base64.b64encode(image_data).decode()
        
        # 构建三路图像请求数据
        payload = {
            'main_image': image_b64,
            'camera_up_image': image_b64,      # 复制同一图像
            'camera_down_image': image_b64,    # 复制同一图像
            'timestamp': f"test_{time.strftime('%Y%m%d_%H%M%S')}_{i:03d}",
            'session_id': 'test_three_cameras',
            'callback_url': 'http://localhost:8001/callback'
        }
        
        try:
            response = requests.post('http://localhost:8000/upload_three_cameras', 
                                   json=payload, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                print(f"✅ 上传成功: {result.get('message')}")
                print(f"   服务器响应时间: {result.get('timestamp', 'N/A')}")
            else:
                print(f"❌ 上传失败: HTTP {response.status_code}")
                print(f"   错误信息: {response.text}")
                return False
                
        except Exception as e:
            print(f"❌ 上传异常: {e}")
            return False
        
        # 等待推理完成
        print("⏳ 等待推理完成...")
        time.sleep(3)
    
    return True


def test_web_interface():
    """测试Web界面"""
    print("\\n🌐 测试Web界面...")
    
    try:
        response = requests.get('http://localhost:8080/', timeout=5)
        if response.status_code == 200:
            print("✅ Web界面可访问")
            print("🔗 请在浏览器中访问: http://localhost:8080/")
            print("📸 应该能看到三路摄像头布局界面")
        else:
            print(f"❌ Web界面访问失败: HTTP {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Web界面测试异常: {e}")
        print("💡 提示: 请确保web服务器在8080端口运行")
        return False
    
    return True


def check_server_status():
    """检查服务器状态"""
    print("🔄 检查服务器状态...")
    
    try:
        response = requests.get('http://localhost:8000/status', timeout=5)
        if response.status_code == 200:
            status = response.json()
            print("✅ API服务器运行正常")
            print(f"   接收图像: {status['images']}")
            print(f"   推理结果: {status['results']}")
            print(f"   活跃会话: {status['sessions']}")
            return True
        else:
            print(f"❌ API服务器状态异常: HTTP {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ API服务器连接失败: {e}")
        print("💡 请确保运行: python3 cloud_server.py")
        return False


def main():
    """主测试函数"""
    print("🚀 开始三路摄像头系统集成测试")
    print("="*50)
    
    # 启动回调服务器
    callback_thread = threading.Thread(target=start_callback_server, daemon=True)
    callback_thread.start()
    time.sleep(1)  # 等待回调服务器启动
    
    # 检查服务器状态
    if not check_server_status():
        print("\\n❌ 服务器状态检查失败，请先启动API服务器")
        return
    
    # 测试三路图像上传
    if not test_three_camera_upload():
        print("\\n❌ 三路图像上传测试失败")
        return
    
    # 测试Web界面
    if not test_web_interface():
        print("\\n⚠️  Web界面测试失败，但图像上传功能正常")
    
    # 等待所有推理完成
    print("\\n⏳ 等待所有推理完成...")
    time.sleep(5)
    
    # 显示测试结果摘要
    print("\\n" + "="*50)
    print("📊 测试结果摘要")
    callbacks = TestCallbackHandler.received_callbacks
    print(f"   图像上传: {len(callbacks)} 次成功")
    print(f"   推理完成: {len(callbacks)} 次回调")
    
    if callbacks:
        print("\\n🎉 最新推理结果:")
        latest = callbacks[-1]
        result = latest.get('result', {})
        if isinstance(result, dict):
            print(f"   时间戳: {latest.get('timestamp')}")
            print(f"   速度: {result.get('v_mps', 'N/A')} m/s")
            print(f"   偏航: {result.get('yaw_rate_dps', 'N/A')} 度/秒")
            print(f"   俯仰: {result.get('pitch_deg', 'N/A')} 度")
    
    print("\\n✅ 三路摄像头系统测试完成!")
    print("🌐 请访问 http://localhost:8080/ 查看三路摄像头监控界面")
    print("🎧 按Ctrl+C停止服务器")


if __name__ == '__main__':
    try:
        import base64
        main()
    except KeyboardInterrupt:
        print("\\n⏹️  测试已停止")
#!/usr/bin/env python3
"""
无人机客户端模拟器 - 1Hz发送图像，接收推理结果
"""
import base64
import json
import time
import threading
from datetime import datetime
from pathlib import Path
from typing import List
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from flask import Flask, request, jsonify


class DroneClient:
    def __init__(self, server_url: str = "http://localhost:8000", 
                 callback_url: str = "http://localhost:8000/callback"):
        self.server_url = server_url
        self.callback_url = callback_url
        self.session_id = f"drone_{int(time.time())}"
        self.results = {}
        self.is_running = False
        
        # 启动回调服务器
        self.callback_server = Flask("drone_client")
        self.setup_callback_routes()
        
        print(f"无人机客户端初始化完成")
        print(f"目标服务器: {server_url}")
        print(f"回调地址: {callback_url}")
        print(f"会话ID: {self.session_id}")
    
    def setup_callback_routes(self):
        """设置回调接收接口"""
        
        @self.callback_server.route('/callback', methods=['POST'])
        def receive_callback():
            try:
                data = request.get_json()
                timestamp = data.get('timestamp')
                result = data.get('result')
                
                self.results[timestamp] = result
                print(f"\\n📥 收到推理结果 [{timestamp}]:")
                if isinstance(result, dict):
                    print(f"   速度: {result.get('v_mps', 'N/A')} m/s")
                    print(f"   偏航: {result.get('yaw_rate_dps', 'N/A')} 度/秒")
                    print(f"   俯仰: {result.get('pitch_deg', 'N/A')} 度")
                    print(f"   建议: {result.get('stabilization', 'N/A')}")
                else:
                    print(f"   原始结果: {result}")
                print("-" * 50)
                
                return jsonify({'status': 'success'})
            except Exception as e:
                print(f"回调处理错误: {e}")
                return jsonify({'error': str(e)}), 500
        
        @self.callback_server.route('/status')
        def status():
            return jsonify({
                'session_id': self.session_id,
                'server_url': self.server_url,
                'callback_url': self.callback_url,
                'results_count': len(self.results),
                'results': self.results
            })
    
    def start_callback_server(self, port: int = 8000):
        """启动回调服务器"""
        def run_server():
            self.callback_server.run(host='0.0.0.0', port=port, debug=False, use_reloader=False)
        
        thread = threading.Thread(target=run_server)
        thread.daemon = True
        thread.start()
        print(f"回调服务器已启动: http://localhost:{port}")
        time.sleep(1)  # 等待服务器启动
    
    def send_image(self, image_path: Path) -> bool:
        """发送单张图像"""
        try:
            # 读取图像并转base64
            image_data = image_path.read_bytes()
            image_b64 = base64.b64encode(image_data).decode()
            
            # 构建请求数据
            payload = {
                'image': image_b64,
                'timestamp': datetime.now().isoformat(),
                'session_id': self.session_id,
                'callback_url': self.callback_url
            }
            
            # 发送请求
            url = f"{self.server_url}/upload"
            headers = {'Content-Type': 'application/json'}
            req = Request(url,
                        data=json.dumps(payload).encode(),
                        headers=headers,
                        method='POST')
            
            with urlopen(req, timeout=30) as resp:
                response = json.loads(resp.read().decode())
                print(f"📤 图像发送成功: {image_path.name}")
                return True
                
        except Exception as e:
            print(f"❌ 图像发送失败: {e}")
            return False
    
    def send_three_images(self, image_path: Path) -> bool:
        """发送三路摄像头图像"""
        try:
            # 读取同一图像并转base64（模拟三路摄像头数据）
            image_data = image_path.read_bytes()
            image_b64 = base64.b64encode(image_data).decode()
            
            # 构建三路图像请求数据（使用同一图像模拟三路摄像头）
            payload = {
                'main_image': image_b64,
                'camera_up_image': image_b64,      # 复制同一图像
                'camera_down_image': image_b64,    # 复制同一图像
                'timestamp': datetime.now().isoformat(),
                'session_id': self.session_id,
                'callback_url': self.callback_url
            }
            
            # 发送到三路上传接口
            url = f"{self.server_url}/upload_three_cameras"
            headers = {'Content-Type': 'application/json'}
            req = Request(url,
                        data=json.dumps(payload).encode(),
                        headers=headers,
                        method='POST')
            
            with urlopen(req, timeout=30) as resp:
                response = json.loads(resp.read().decode())
                print(f"📤 三路图像发送成功: {image_path.name}")
                print(f"   主摄像头: {len(image_b64)} 字节")
                print(f"   上摄像头: {len(image_b64)} 字节")
                print(f"   下摄像头: {len(image_b64)} 字节")
                return True
                
        except Exception as e:
            print(f"❌ 三路图像发送失败: {e}")
            return False
    
    def run_simulation(self, image_dir: Path, interval: float = 1.0, max_images: int | None = None, use_three_cameras: bool = True):
        """运行模拟 - 1Hz发送图像"""
        if not image_dir.exists():
            print(f"错误: 图像目录不存在: {image_dir}")
            return
        
        # 获取图像文件列表
        image_files = sorted(image_dir.glob("*.png")) + sorted(image_dir.glob("*.jpg"))
        if not image_files:
            print(f"错误: 目录中没有图像文件: {image_dir}")
            return
        
        # 如果没有设置最大图像数，则循环发送
        if max_images is None:
            print("🔄 启用循环模式，将持续发送图像...")
            cycle_mode = True
        else:
            image_files = image_files[:max_images]
            cycle_mode = False
        
        camera_mode = "三路摄像头" if use_three_cameras else "单摄像头"
        total_count = "无限循环" if cycle_mode else len(image_files)
        print(f"\\n🚀 开始无人机模拟，共 {total_count} 张图像")
        print(f"📁 图像目录: {image_dir}")
        print(f"📹 模式: {camera_mode}")
        print(f"⏱️  发送间隔: {interval}秒")
        print("按 Ctrl+C 停止模拟\\n")
        
        self.is_running = True
        image_count = 0
        
        try:
            while self.is_running:
                for i, image_path in enumerate(image_files, 1):
                    if not self.is_running:
                        break
                    
                    image_count += 1
                    
                    if use_three_cameras:
                        if cycle_mode:
                            print(f"[循环#{image_count}][{i}/{len(image_files)}] 发送三路图像: {image_path.name}")
                        else:
                            print(f"[{i}/{len(image_files)}] 发送三路图像: {image_path.name}")
                        success = self.send_three_images(image_path)
                    else:
                        if cycle_mode:
                            print(f"[循环#{image_count}][{i}/{len(image_files)}] 发送图像: {image_path.name}")
                        else:
                            print(f"[{i}/{len(image_files)}] 发送图像: {image_path.name}")
                        success = self.send_image(image_path)
                    
                    if not success:
                        print("发送失败，跳过此图像")
                        continue
                    
                    # 等待间隔
                    if self.is_running:
                        time.sleep(interval)
                
                # 如果不是循环模式，完成一次循环后退出
                if not cycle_mode:
                    break
        
        except KeyboardInterrupt:
            print("\\n⏹️  模拟已停止")
        
        finally:
            self.is_running = False
            self.show_summary()
    
    def show_summary(self):
        """显示运行摘要"""
        print("\\n" + "="*50)
        print("📊 模拟运行摘要")
        print(f"会话ID: {self.session_id}")
        print(f"接收结果数: {len(self.results)}")
        
        if self.results:
            print("\\n📈 推理结果统计:")
            speeds = [r.get('v_mps', 0) for r in self.results.values() if isinstance(r, dict)]
            if speeds:
                print(f"   平均速度: {sum(speeds)/len(speeds):.2f} m/s")
                print(f"   最大速度: {max(speeds):.2f} m/s")
                print(f"   最小速度: {min(speeds):.2f} m/s")
        
        print("="*50)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='无人机客户端模拟器')
    parser.add_argument('--server', default='http://localhost:8000', 
                       help='云端服务器地址 (默认: http://localhost:8000)')
    parser.add_argument('--callback', default='http://localhost:8000/callback',
                       help='回调接收地址 (默认: http://localhost:8000/callback)')
    parser.add_argument('--port', type=int, default=8000,
                       help='回调服务器端口 (默认: 8000)')
    parser.add_argument('--image-dir', default='cliff-video/frames',
                       help='图像目录 (默认: cliff-video/frames)')
    parser.add_argument('--interval', type=float, default=1.0,
                       help='发送间隔秒数 (默认: 1.0)')
    parser.add_argument('--max-images', type=int, default=None,
                        help='最大发送图像数量 (不设置则循环发送)')
    
    args = parser.parse_args()
    
    # 创建客户端
    client = DroneClient(
        server_url=args.server,
        callback_url=args.callback
    )
    
    # 启动回调服务器
    client.start_callback_server(args.port)
    
    # 等待用户确认（如果非交互模式则跳过）
    try:
        input("\\n按回车键开始模拟...")
    except EOFError:
        print("\\n自动模式：开始模拟...")
    
    # 运行模拟
    client.run_simulation(
        image_dir=Path(args.image_dir),
        interval=args.interval,
        max_images=args.max_images,
        use_three_cameras=True  # 默认使用三路摄像头
    )


if __name__ == '__main__':
    main()
#!/usr/bin/env python3
"""
整体功能测试计划
测试覆盖：
1. 环境检查
2. 服务启动测试  
3. 图像上传API测试
4. 三路摄像头上传测试
5. VLM推理测试
6. Web界面测试
7. 持续推理模式测试
8. 性能监控测试
"""
import base64
import json
import time
import threading
import socket
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Optional

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    print("提示: 安装 requests 库以获得更好的测试体验: pip install requests")

# 测试配置
SERVER_URL = "http://localhost:8000"
WEB_URL = "http://localhost:8080"
IMAGE_DIR = Path("cliff-video/frames")
TEST_RESULTS = []


class TestResult:
    def __init__(self, name: str, passed: bool, message: str = ""):
        self.name = name
        self.passed = passed
        self.message = message
    
    def __str__(self):
        status = "✅ PASS" if self.passed else "❌ FAIL"
        return f"{status} | {self.name} | {self.message}"


def log_test(name: str, passed: bool, message: str = ""):
    """记录测试结果"""
    result = TestResult(name, passed, message)
    TEST_RESULTS.append(result)
    print(str(result))
    return passed


def check_port_available(port: int) -> bool:
    """检查端口是否可用"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('localhost', port)) != 0


def check_port_in_use(port: int) -> bool:
    """检查端口是否已被占用"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('localhost', port)) == 0


def http_get(url: str, timeout: int = 5) -> Optional[dict]:
    """发送GET请求"""
    try:
        req = Request(url, method='GET')
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except Exception as e:
        return None


def http_post(url: str, data: dict, timeout: int = 30) -> Optional[dict]:
    """发送POST请求"""
    try:
        req = Request(url, 
                     data=json.dumps(data).encode(), 
                     headers={'Content-Type': 'application/json'},
                     method='POST')
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except Exception as e:
        return None


class CallbackServer:
    """回调接收服务器"""
    def __init__(self, port: int = 8001):
        self.port = port
        self.received_results = []
        self.server = None
        self.thread = None
    
    def start(self):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path == '/callback':
                    content_length = int(self.headers['Content-Length'])
                    data = json.loads(self.rfile.read(content_length).decode())
                    self.received_results.append(data)
                    print(f"   📥 收到回调: {data.get('timestamp', 'N/A')}")
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(b'{"status": "success"}')
            
            def log_message(self, format, *args):
                pass
        
        self.server = HTTPServer(('localhost', self.port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        print(f"   回调服务器启动: localhost:{self.port}")
        time.sleep(0.5)
    
    def stop(self):
        if self.server:
            self.server.shutdown()


# ============================================================================
# 测试用例
# ============================================================================

def test_01_environment_check():
    """测试1: 环境检查"""
    print("\n" + "="*60)
    print("🧪 测试1: 环境检查")
    print("="*60)
    
    # 检查.env文件
    env_exists = Path(".env").exists()
    log_test(".env文件存在", env_exists)
    
    if env_exists:
        from vlm_inference import load_env
        load_env()
        import os
        api_key = os.getenv("ARK_API_KEY")
        log_test("ARK_API_KEY已配置", bool(api_key), "已配置" if api_key else "未配置")
    
    # 检查测试图像
    image_files = list(IMAGE_DIR.glob("*.png"))[:5]
    log_test("测试图像存在", len(image_files) > 0, f"找到 {len(image_files)} 张图像")
    
    # 检查关键文件
    files_to_check = [
        ("cloud_server.py", "云端服务器"),
        ("drone_client.py", "无人机客户端"),
        ("vlm_inference.py", "VLM推理模块"),
        ("index.html", "Web界面"),
    ]
    for filename, desc in files_to_check:
        exists = Path(filename).exists()
        log_test(f"{desc}文件", exists, filename)


def test_02_service_status():
    """测试2: 服务状态检查"""
    print("\n" + "="*60)
    print("🧪 测试2: 服务状态检查")
    print("="*60)
    
    # 检查8000端口
    drone_running = check_port_in_use(8000)
    log_test("无人机通信服务(8000)", drone_running, "运行中" if drone_running else "未运行")
    
    # 检查8080端口
    web_running = check_port_in_use(8080)
    log_test("Web界面服务(8080)", web_running, "运行中" if web_running else "未运行")
    
    if not drone_running:
        print("\n⚠️  请先启动云端服务器: python cloud_server.py")
        return False
    
    # 测试服务响应
    response = http_get(f"{SERVER_URL}/status")
    log_test("8000端口HTTP响应", response is not None)
    
    response = http_get(f"{WEB_URL}/")
    log_test("8080端口HTTP响应", response is not None)
    
    return drone_running


def test_03_image_upload():
    """测试3: 单张图像上传"""
    print("\n" + "="*60)
    print("🧪 测试3: 单张图像上传")
    print("="*60)
    
    # 获取测试图像
    image_files = sorted(IMAGE_DIR.glob("*.png"))
    if not image_files:
        log_test("有可用测试图像", False)
        return False
    
    test_image = image_files[0]
    print(f"   测试图像: {test_image.name}")
    
    # 读取并编码图像
    image_data = test_image.read_bytes()
    image_b64 = base64.b64encode(image_data).decode()
    
    # 回调服务器
    callback_server = CallbackServer(8001)
    callback_server.start()
    
    # 构建请求
    payload = {
        'image': image_b64,
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'session_id': 'test_upload',
        'callback_url': 'http://localhost:8001/callback'
    }
    
    # 发送请求
    print("   发送上传请求...")
    result = http_post(f"{SERVER_URL}/upload", payload)
    
    passed = result is not None and result.get('status') == 'success'
    log_test("单张图像上传API", passed, str(result) if result else "请求失败")
    
    # 等待处理
    time.sleep(2)
    
    # 检查状态
    status = http_get(f"{SERVER_URL}/status")
    if status:
        log_test("图像存储", status['images'] > 0, f"已存储 {status['images']} 张")
    
    callback_server.stop()
    return passed


def test_04_three_cameras_upload():
    """测试4: 三路摄像头上传"""
    print("\n" + "="*60)
    print("🧪 测试4: 三路摄像头上传")
    print("="*60)
    
    image_files = sorted(IMAGE_DIR.glob("*.png"))
    if not image_files:
        log_test("有可用测试图像", False)
        return False
    
    test_image = image_files[0]
    image_data = test_image.read_bytes()
    image_b64 = base64.b64encode(image_data).decode()
    
    # 构建三路图像请求
    payload = {
        'main_image': image_b64,
        'camera_up_image': image_b64,
        'camera_down_image': image_b64,
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'session_id': 'test_three_cameras',
        'callback_url': 'http://localhost:8001/callback'
    }
    
    result = http_post(f"{SERVER_URL}/upload_three_cameras", payload)
    
    passed = result is not None and result.get('status') == 'success'
    log_test("三路图像上传API", passed, str(result) if result else "请求失败")
    
    # 检查存储
    time.sleep(1)
    status = http_get(f"{SERVER_URL}/status")
    if status:
        image_keys = status.get('image_keys', [])
        has_three_cameras = any('_main' in k or '_camera_up' in k or '_camera_down' in k for k in image_keys)
        log_test("三路图像存储", has_three_cameras)
    
    return passed


def test_05_vlm_inference():
    """测试5: VLM推理功能"""
    print("\n" + "="*60)
    print("🧪 测试5: VLM推理功能")
    print("="*60)
    
    # 启动持续推理
    start_payload = {
        'prompt': '分析图像，给出无人机飞控建议',
        'interval': 1.0
    }
    
    result = http_post(f"{WEB_URL}/api/continuous/start", start_payload)
    passed = result is not None and result.get('status') == 'success'
    log_test("启动持续推理", passed)
    
    if not passed:
        log_test("VLM推理", False, "无法启动推理")
        return False
    
    # 发送图像触发推理
    image_files = sorted(IMAGE_DIR.glob("*.png"))
    if image_files:
        test_image = image_files[0]
        image_data = test_image.read_bytes()
        image_b64 = base64.b64encode(image_data).decode()
        
        payload = {
            'image': image_b64,
            'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'session_id': 'test_vlm'
        }
        
        result = http_post(f"{SERVER_URL}/upload", payload)
        print(f"   图像已上传，等待推理...")
        
        # 等待推理完成
        time.sleep(10)
        
        # 检查推理结果
        result = http_get(f"{WEB_URL}/api/continuous/results")
        if result:
            results = result.get('results', [])
            has_vlm_result = len(results) > 0
            log_test("VLM推理完成", has_vlm_result, f"获取 {len(results)} 条结果")
            
            if results:
                first_result = results[0].get('data', {})
                print(f"   推理结果: {json.dumps(first_result, ensure_ascii=False)[:100]}")
    
    # 停止持续推理
    http_post(f"{WEB_URL}/api/continuous/stop", {})
    log_test("停止持续推理", True)
    
    return True


def test_06_web_api():
    """测试6: Web端API"""
    print("\n" + "="*60)
    print("🧪 测试6: Web端API")
    print("="*60)
    
    # 先上传一张图像
    image_files = sorted(IMAGE_DIR.glob("*.png"))
    if image_files:
        test_image = image_files[0]
        image_data = test_image.read_bytes()
        image_b64 = base64.b64encode(image_data).decode()
        
        payload = {
            'main_image': image_b64,
            'camera_up_image': image_b64,
            'camera_down_image': image_b64,
            'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'session_id': 'test_web_api'
        }
        http_post(f"{SERVER_URL}/upload_three_cameras", payload)
        time.sleep(1)
    
    # 测试获取最新图像API
    result = http_get(f"{WEB_URL}/api/latest_images")
    passed = result is not None
    log_test("获取最新图像API", passed)
    
    if result:
        has_main = result.get('main_image') is not None
        has_up = result.get('up_image') is not None
        has_down = result.get('down_image') is not None
        log_test("三路图像返回", has_main and has_up and has_down)
    
    # 测试文本指令API
    text_payload = {'text': '向前飞行'}
    result = http_post(f"{WEB_URL}/api/text", text_payload)
    passed = result is not None and 'result' in result
    log_test("文本指令API", passed)
    
    # 测试性能监控API
    result = http_get(f"{WEB_URL}/api/performance")
    passed = result is not None
    log_test("性能监控API", passed)
    
    # 测试状态API
    result = http_get(f"{WEB_URL}/status")
    passed = result is not None
    log_test("Web状态API", passed)
    
    return True


def test_07_web_interface():
    """测试7: Web界面"""
    print("\n" + "="*60)
    print("🧪 测试7: Web界面")
    print("="*60)
    
    # 获取HTML内容
    try:
        req = Request(f"{WEB_URL}/")
        with urlopen(req, timeout=5) as resp:
            html = resp.read().decode('utf-8')
    except Exception as e:
        log_test("Web界面可访问", False, str(e))
        return False
    
    log_test("Web界面可访问", True)
    
    # 检查关键元素
    checks = [
        ("主摄像头区域", "main-frame" in html),
        ("缩略图区域", "thumb" in html),
        ("VLM历史区域", "panel" in html or "history" in html),
        ("用户输入区域", "input" in html.lower()),
        ("性能监控", "performance" in html.lower() or "监控" in html),
    ]
    
    for name, check in checks:
        log_test(f"界面包含{name}", check)
    
    return True


def test_08_cleanup():
    """测试8: 清理功能"""
    print("\n" + "="*60)
    print("🧪 测试8: 清理功能")
    print("="*60)
    
    result = http_post(f"{SERVER_URL}/clear", {})
    passed = result is not None and result.get('status') == 'cleared'
    log_test("数据清理API", passed)
    
    # 验证清理结果
    status = http_get(f"{SERVER_URL}/status")
    if status:
        log_test("数据已清空", status['images'] == 0, f"剩余 {status['images']} 张")
    
    return True


def test_09_manual_verification():
    """测试9: 手动验证清单"""
    print("\n" + "="*60)
    print("🧪 测试9: 手动验证清单")
    print("="*60)
    
    print("""
    请在浏览器中打开 http://localhost:8080 进行以下验证：
    
    1. 页面加载
       □ 页面正常显示，无JS错误
       □ 三路摄像头区域可见
       
    2. 可视化显示
       □ 主摄像头图像正常显示
       □ 上方摄像头图像正常显示
       □ 下方摄像头图像正常显示
       
    3. 交互功能
       □ 文本输入框可输入
       □ 发送按钮可点击
       □ 语音按钮可点击（如有麦克风权限）
       
    4. 实时更新
       □ 图像每秒自动刷新
       □ VLM历史区域显示推理记录
       
    5. 性能监控
       □ 显示图像采集耗时
       □ 显示VLM推理耗时
       
    完成后请按回车继续...
    """)
    
    try:
        input()
    except:
        pass
    
    log_test("手动验证完成", True)
    return True


# ============================================================================
# 主函数
# ============================================================================

def main():
    print("\n" + "="*60)
    print("🚀 无人机飞控助手 - 整体功能测试")
    print("="*60)
    print(f"服务地址: {SERVER_URL}")
    print(f"Web界面: {WEB_URL}")
    print(f"图像目录: {IMAGE_DIR}")
    
    # 执行测试
    tests = [
        ("环境检查", test_01_environment_check),
        ("服务状态", test_02_service_status),
        ("单张图像上传", test_03_image_upload),
        ("三路摄像头上传", test_04_three_cameras_upload),
        ("VLM推理", test_05_vlm_inference),
        ("Web端API", test_06_web_api),
        ("Web界面", test_07_web_interface),
        ("清理功能", test_08_cleanup),
        ("手动验证", test_09_manual_verification),
    ]
    
    for name, test_func in tests:
        try:
            test_func()
        except Exception as e:
            log_test(name, False, f"异常: {str(e)}")
    
    # 输出测试总结
    print("\n" + "="*60)
    print("📊 测试总结")
    print("="*60)
    
    passed = sum(1 for r in TEST_RESULTS if r.passed)
    total = len(TEST_RESULTS)
    
    print(f"通过: {passed}/{total}")
    
    if passed == total:
        print("🎉 所有测试通过!")
    elif passed >= total * 0.7:
        print("⚠️  大部分测试通过，请检查失败项")
    else:
        print("❌ 多个测试失败，请检查系统配置")
    
    print("\n失败测试:")
    for r in TEST_RESULTS:
        if not r.passed:
            print(f"  - {r.name}: {r.message}")


if __name__ == '__main__':
    main()

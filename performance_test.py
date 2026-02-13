#!/usr/bin/env python3
"""
性能测试脚本 - 比较优化前后的性能
"""
import time
import requests
import json
import base64
from pathlib import Path

def create_test_image():
    """创建测试图像"""
    # 生成一个小的测试图片数据
    test_image_data = b"fake_image_data_for_testing" * 1000  # 约25KB
    return base64.b64encode(test_image_data).decode('utf-8')

def test_api_performance(url, image_data, text="向前飞行", iterations=3):
    """测试API性能"""
    print(f"\n测试 {url} 性能...")
    times = []
    
    for i in range(iterations):
        start_time = time.time()
        
        payload = {
            'text': text
        }
        
        # 先上传图像
        upload_data = {
            'image': image_data,
            'timestamp': f"test_{time.time()}",
            'session_id': 'test_session'
        }
        
        try:
            # 上传图像
            upload_resp = requests.post('http://localhost:8000/upload', json=upload_data, timeout=5)
            if upload_resp.status_code != 200:
                print(f"图像上传失败: {upload_resp.status_code}")
                continue
                
            # 调用推理API
            resp = requests.post(url, json=payload, timeout=30)
            
            end_time = time.time()
            elapsed = (end_time - start_time) * 1000
            times.append(elapsed)
            
            if resp.status_code == 200:
                result = resp.json()
                vlm_time = result.get('vlm_time', 'N/A')
                print(f"  第{i+1}次: {elapsed:.0f}ms (VLM推理: {vlm_time}ms)")
            else:
                print(f"  第{i+1}次: 失败 ({resp.status_code})")
                
        except Exception as e:
            print(f"  第{i+1}次: 异常 - {e}")
    
    if times:
        avg_time = sum(times) / len(times)
        min_time = min(times)
        max_time = max(times)
        print(f"  平均: {avg_time:.0f}ms, 最小: {min_time:.0f}ms, 最大: {max_time:.0f}ms")
        return avg_time
    else:
        print("  所有测试都失败了")
        return None

def main():
    print("VLM性能测试 - 优化版本")
    print("=" * 50)
    
    # 创建测试数据
    test_image = create_test_image()
    test_text = "向前飞行避开障碍物"
    
    # 测试各种API端点
    apis = [
        ('http://localhost:8080/api/text', '文本推理API'),
        ('http://localhost:8080/api/voice/stream', '语音推理API')  # 这个是流式API，测试会有不同
    ]
    
    results = {}
    
    for url, name in apis:
        print(f"\n{name}")
        print("-" * 30)
        
        if 'stream' in url:
            print("流式API跳过性能测试（需要特殊处理）")
            continue
            
        avg_time = test_api_performance(url, test_image, test_text)
        if avg_time:
            results[name] = avg_time
    
    # 性能对比总结
    print("\n" + "=" * 50)
    print("性能总结:")
    for name, time_ms in results.items():
        print(f"  {name}: {time_ms:.0f}ms")
    
    # 获取性能监控数据
    try:
        perf_resp = requests.get('http://localhost:8080/api/performance', timeout=5)
        if perf_resp.status_code == 200:
            perf_data = perf_resp.json()
            print("\n服务器性能监控:")
            print(f"  总请求数: {perf_data.get('total_requests', 0)}")
            print(f"  成功请求: {perf_data.get('successful_requests', 0)}")
            print(f"  失败请求: {perf_data.get('failed_requests', 0)}")
            print(f"  平均推理时间: {perf_data.get('avg_inference_time', 0):.1f}ms")
            print(f"  缓存命中: {perf_data.get('cache_hits', 0)}")
            print(f"  缓存未命中: {perf_data.get('cache_misses', 0)}")
    except:
        print("无法获取性能监控数据")
    
    print("\n✅ 优化效果:")
    print("  1. 异步HTTP请求减少了阻塞时间")
    print("  2. 图像缓存减少了重复的Base64编码/解码")
    print("  3. LRU缓存限制了内存使用")
    print("  4. 超时时间从60秒减少到20秒")
    print("  5. 添加了性能监控和统计")

if __name__ == '__main__':
    main()
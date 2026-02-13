#!/usr/bin/env python3
"""
VLM推理模块 - 提取自analyze_drone_motion.py的核心推理逻辑
"""
import base64
import json
import os
import sys
from pathlib import Path
from typing import List, Optional, Dict, Any
from urllib.request import Request, urlopen
from urllib.error import HTTPError


def load_env(env_path: Path = None) -> None:
    """加载环境变量"""
    if env_path is None:
        env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def image_to_data_url(image_path: Path) -> str:
    """图像转base64 data URL"""
    data = image_path.read_bytes()
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def extract_output_text(response_json: dict) -> str:
    """提取响应文本"""
    # 优先从choices中获取（标准OpenAI格式）
    choices = response_json.get("choices", [])
    if choices and len(choices) > 0:
        message = choices[0].get("message", {})
        content = message.get("content", "")
        if content:
            return content
    
    # 尝试从output中获取（方舟格式）
    output = response_json.get("output", [])
    texts = []
    for item in output:
        if item.get("type") != "message":
            continue
        for part in item.get("content", []):
            if part.get("type") == "output_text":
                texts.append(part.get("text", ""))
    return "\n".join(t for t in texts if t)


def infer_single_frame(image_path: Path, model: str = None) -> Optional[Dict[str, Any]]:
    """单帧推理"""
    load_env()
    
    api_key = os.getenv("ARK_API_KEY")
    base_url = os.getenv("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
    model = model or os.getenv("ARK_MODEL", "doubao-seed-1-8-251228")
    
    if not api_key:
        print("错误: 未设置ARK_API_KEY", file=sys.stderr)
        return None
    
    # 构建请求
    image_url = image_to_data_url(image_path)
    content = [{"type": "input_image", "image_url": image_url}]
    
    # 添加提示词
    prompt_path = Path("promt.md")
    if prompt_path.exists():
        prompt = prompt_path.read_text(encoding="utf-8").strip()
        text_content = {"type": "text", "text": prompt}
    else:
        text_content = {"type": "text", "text": "基于这张图像给出无人机运镜建议。"}
    
    # 重新组织内容格式
    messages = [
        {"role": "system", "content": "只根据图像给出无人机运镜建议。"},
        {"role": "user", "content": [text_content, {"type": "image_url", "image_url": {"url": image_url}}]}
    ]
    
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 256,
        "temperature": 0.3,
        "stream": False,
    }
    
    # 发送请求
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(url, data=data, headers=headers, method="POST")
    
    try:
        with urlopen(req, timeout=60) as resp:
            body = resp.read().decode("utf-8")
    except HTTPError as e:
        error_body = e.read().decode("utf-8") if e.fp else ""
        print(f"VLM推理失败: HTTP {e.code}", file=sys.stderr)
        if error_body:
            print(error_body, file=sys.stderr)
        return None
    
    # 解析响应
    response_json = json.loads(body)
    print(f"API响应: {json.dumps(response_json, ensure_ascii=False, indent=2)[:500]}...")
    
    output_text = extract_output_text(response_json)
    
    if not output_text:
        # 尝试直接从choices中获取
        choices = response_json.get("choices", [])
        if choices and len(choices) > 0:
            message = choices[0].get("message", {})
            content = message.get("content", "")
            if content:
                output_text = content
        
        if not output_text:
            print("VLM未返回有效输出", file=sys.stderr)
            return None
    
    # 尝试解析JSON
    try:
        result = json.loads(output_text)
        return result
    except json.JSONDecodeError:
        print(f"VLM返回非JSON格式: {output_text}", file=sys.stderr)
        return {"raw_response": output_text}


def infer_multi_frames(image_paths: List[Path], window_size: int = 5, step_size: int = 1) -> List[Dict[str, Any]]:
    """多帧滑动窗口推理"""
    if len(image_paths) < window_size:
        # 少于窗口大小，只做单次推理
        result = infer_single_frame(image_paths[0])
        return [result] if result else []
    
    results = []
    previous_response_id = None
    cache_enabled = True
    
    for i in range(0, len(image_paths) - window_size + 1, step_size):
        window = image_paths[i:i + window_size]
        
        # 构建内容
        image_content = [{"type": "image_url", "image_url": {"url": image_to_data_url(img_path)}} for img_path in window]
        
        # 添加提示词
        prompt_path = Path("promt.md")
        if prompt_path.exists():
            prompt = prompt_path.read_text(encoding="utf-8").strip()
            text_content = {"type": "text", "text": prompt}
        else:
            text_content = {"type": "text", "text": "基于这组连续图像给出无人机运镜建议。"}
        
        # 构建请求（使用缓存机制）
        load_env()
        api_key = os.getenv("ARK_API_KEY")
        base_url = os.getenv("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
        model = os.getenv("ARK_MODEL", "doubao-seed-1-8-251228")
        
        messages = [
            {"role": "system", "content": "只根据图像给出无人机运镜建议。"},
            {"role": "user", "content": [text_content] + image_content}
        ]
        
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": 256,
            "temperature": 0.3,
            "stream": False,
        }
        
        if cache_enabled:
            payload["caching"] = {"type": "enabled"}
            if previous_response_id:
                payload["previous_response_id"] = previous_response_id
        
        # 发送请求
        url = f"{base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = Request(url, data=data, headers=headers, method="POST")
        
        try:
            with urlopen(req, timeout=60) as resp:
                body = resp.read().decode("utf-8")
        except HTTPError as e:
            if e.code == 403 and "AccessDenied.CacheService" in e.read().decode():
                cache_enabled = False
                payload.pop("caching", None)
                payload.pop("previous_response_id", None)
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                req = Request(url, data=data, headers=headers, method="POST")
                try:
                    with urlopen(req, timeout=60) as resp:
                        body = resp.read().decode("utf-8")
                except HTTPError:
                    continue
            else:
                continue
        
        response_json = json.loads(body)
        output_text = extract_output_text(response_json)
        
        if output_text:
            try:
                result = json.loads(output_text)
                results.append(result)
                previous_response_id = response_json.get("id")
            except json.JSONDecodeError:
                print(f"窗口 {i+1}-{i+window_size} 返回非JSON: {output_text}")
    
    return results


if __name__ == "__main__":
    # 测试单帧推理
    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])
        if image_path.exists():
            result = infer_single_frame(image_path)
            if result:
                print(json.dumps(result, ensure_ascii=False, indent=2))
#!/usr/bin/env python3
"""
三路摄像头数据准备脚本
复制现有cliff-video/frames图像到三个目录模拟三路摄像头
"""
import shutil
from pathlib import Path


def create_three_camera_data():
    """创建三路摄像头数据"""
    print("🎥 开始创建三路摄像头数据...")
    
    # 创建三个目录
    base_dir = Path('camera_frames')
    camera_types = ['main', 'camera_up', 'camera_down']
    
    for cam_type in camera_types:
        cam_dir = base_dir / cam_type
        cam_dir.mkdir(parents=True, exist_ok=True)
        print(f"✅ 创建目录: {cam_dir}")
    
    # 源图像目录
    source_dir = Path('cliff-video/frames')
    if not source_dir.exists():
        print(f"❌ 源目录不存在: {source_dir}")
        return False
    
    # 获取所有PNG图像文件
    frame_files = sorted(source_dir.glob('frame_*.png'))
    print(f"📸 找到 {len(frame_files)} 帧图像")
    
    if not frame_files:
        print("❌ 没有找到任何PNG图像文件")
        return False
    
    # 复制每帧图像到三个目录
    for i, frame_file in enumerate(frame_files, 1):
        print(f"📋 处理帧 {i}/{len(frame_files)}: {frame_file.name}")
        
        for cam_type in camera_types:
            dest_path = base_dir / cam_type / frame_file.name
            shutil.copy2(frame_file, dest_path)
    
    print("✅ 三路摄像头数据创建完成!")
    
    # 验证结果
    print("\n📊 数据验证:")
    for cam_type in camera_types:
        cam_dir = base_dir / cam_type
        frame_count = len(list(cam_dir.glob('frame_*.png')))
        print(f"   {cam_type}: {frame_count} 帧")
    
    return True


if __name__ == '__main__':
    success = create_three_camera_data()
    if success:
        print("\n🎉 数据准备成功，可以开始后续实施!")
    else:
        print("\n❌ 数据准备失败，请检查源数据")
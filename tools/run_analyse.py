import os
import subprocess
import time

# 定义 5 组消融实验的参数开关
EXPERIMENTS = {
    "Group_1_Baseline": "",
    "Group_2_Spatial_Match": "--use-spatial-match",
    "Group_3_Temporal_Memory": "--use-spatial-match --use-memory",
    "Group_4_Reverse_Init": "--use-spatial-match --use-memory --use-reverse-init",
    "Group_5_Full_System": "--use-spatial-match --use-memory --use-reverse-init --use-anti-interference"
}

# 测试视频路径
TEST_VIDEO = "test_clip.mp4" 
CONF_THRES = 0.10
IMG_SIZE = 960

# 新增一个开关，方便随时控制是否保存视频
SAVE_VIDEO = True 

def run_ablation():
    print("🚀 开始执行消融实验自动化测试...\n")
    print("="*50)
    
    total_start = time.time()
    
    for exp_name, flags in EXPERIMENTS.items():
        print(f"⏳ 正在运行: [{exp_name}]...")
        
        save_flag = "" if SAVE_VIDEO else "--nosave"
        
        # 拼接运行指令 (加入了 --project "runs/ablation" 分离测试数据)
        cmd = (f'python detect_and_track.py --weights yolov7.pt '
               f'--source "{TEST_VIDEO}" --conf-thres {CONF_THRES} --img-size {IMG_SIZE} '
               f'--classes 0 56 24 26 39 41 63 64 66 67 73 '
               f'--project "runs/ablation" --name "{exp_name}" {save_flag} {flags}') 
        
        exp_start = time.time()
        
        # 启动子进程：隐藏标准输出，但捕获错误输出！
        process = subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        
        exp_cost = time.time() - exp_start
        
        if process.returncode == 0:
            print(f"✅ 完成！耗时: {exp_cost:.2f} 秒. 结果保存在 runs/analysis/{exp_name} 中\n")
        else:
            # 如果出错，打印出真实的报错原因，并立刻停止后续实验
            print(f"❌ 运行失败！报错信息如下：\n{process.stderr}\n")
            break 
            
    total_cost = time.time() - total_start
    print("="*50)
    print(f"🎉 自动化测试结束！总耗时: {total_cost:.2f} 秒。")

if __name__ == "__main__":
    if not os.path.exists(TEST_VIDEO):
        print(f"找不到测试视频 {TEST_VIDEO}，请先在文件夹中准备好该视频！")
    else:
        run_ablation()
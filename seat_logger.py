import os
from datetime import datetime

class SeatLogger:
    def __init__(self, log_dir="logs"):
        """初始化日志模块，自动创建 logs 文件夹和按天命名的日志文件"""
        os.makedirs(log_dir, exist_ok=True)
        # 生成类似 sys_audit_20260320.txt 的文件
        self.log_file = os.path.join(log_dir, f"sys_audit_{datetime.now().strftime('%Y%m%d')}.txt")
        self.info("系统启动，审计日志模块已就绪.")

    def _write_log(self, level, msg):
        """底层写入逻辑，带毫秒级时间戳"""
        # 格式化时间：[2026-03-20 15:30:10.125]
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
        log_line = f"[{timestamp}] [{level}] {msg}"
        
        # 1. 打印到控制台（让你的终端看起来很炫酷）
        print(log_line)
        
        # 2. 追加写入到 txt 文件
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(log_line + "\n")

    # ==========================================
    # 工业级语义化日志接口（按需调用）
    # ==========================================
    def info(self, msg):
        """常规信息，如系统初始化、座位分配"""
        self._write_log("INFO", msg)

    def state(self, msg):
        """状态流转信息，如人走、人来、缓冲开始"""
        self._write_log("STATE", msg)

    def filter(self, msg):
        """【高光时刻】记录抗干扰模块默默拦截的误报"""
        self._write_log("FILTER", msg)

    def warning(self, msg):
        """【业务警报】防抖结束，确认为留包，开始倒计时"""
        self._write_log("WARNING", msg)

    def alert(self, msg):
        """【最高级别】倒计时结束，彻底确诊占座！"""
        self._write_log("ALERT", msg)

# 单例模式实例化，方便其他文件直接引入使用
sys_logger = SeatLogger()
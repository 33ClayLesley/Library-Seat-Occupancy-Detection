import sys
import os
import subprocess
import platform  # 【新增】用于判断操作系统以执行精确击杀

# ========================================================
# 强制环境变量指向 PyQt5 插件 (防报错)
import PyQt5
pyqt_plugins_path = os.path.join(os.path.dirname(PyQt5.__file__), "Qt5", "plugins")
os.environ['QT_PLUGIN_PATH'] = pyqt_plugins_path
# ========================================================

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QFileDialog, 
                             QDoubleSpinBox, QTextEdit, QFrame, QCheckBox, QGroupBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont

# 导入 qt-material 主题库
from qt_material import apply_stylesheet

class DetectionThread(QThread):
    output_signal = pyqtSignal(str)
    # 【修改】加入一个布尔值，用于判断是“自然结束(True)”还是“被强制中断(False)”
    finished_signal = pyqtSignal(bool) 

    def __init__(self, cmd):
        super().__init__()
        self.cmd = cmd
        self.is_killed = False

    def run(self):
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        
        self.process = subprocess.Popen(
            self.cmd, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.STDOUT, 
            text=True,
            env=env,
            shell=True
        )

        for line in iter(self.process.stdout.readline, ''):
            if line:
                self.output_signal.emit(line.strip())
        
        self.process.stdout.close()
        self.process.wait()
        
        # 判断结束原因，发射对应信号
        if not self.is_killed:
            self.finished_signal.emit(True)
        else:
            self.finished_signal.emit(False)

    def stop(self):
        # 【核心修复】进程树连根拔起逻辑
        self.is_killed = True
        if hasattr(self, 'process'):
            if platform.system() == "Windows":
                # Windows 下使用 taskkill 强制杀掉进程树 (/T)
                subprocess.call(['taskkill', '/F', '/T', '/PID', str(self.process.pid)], 
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                # 其它操作系统可用
                self.process.kill()

class LibrarySeatGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.video_path = ""
        self.initUI()

    def initUI(self):
        self.setWindowTitle('图书馆座位检测系统面板 (消融实验控制台版)')
        self.resize(800, 680) 
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(15)

        # 标题
        title_label = QLabel("Library Seat Occupancy Detection")
        title_label.setFont(QFont("Segoe UI", 18, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title_label)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        main_layout.addWidget(line)

        # 视频选择区域
        file_layout = QHBoxLayout()
        self.file_label = QLabel("未选择视频文件...")
        
        btn_select_file = QPushButton("📁 导入本地视频")
        btn_select_file.setMinimumHeight(40)
        btn_select_file.clicked.connect(self.select_video)
        
        file_layout.addWidget(self.file_label, stretch=1)
        file_layout.addWidget(btn_select_file)
        main_layout.addLayout(file_layout)

        # 消融实验控制台
        algo_group = QGroupBox("消融实验模块开关 (Ablation Study Modules)")
        algo_group.setFont(QFont("Segoe UI", 10, QFont.Bold))
        algo_layout = QVBoxLayout()
        
        self.cb_spatial = QCheckBox("模块 1: 空间扩大搜索匹配 (--use-spatial-match) [对应 Group 2]")
        self.cb_memory = QCheckBox("模块 2: 时序记忆逻辑兜底 (--use-memory) [对应 Group 3]")
        self.cb_reverse = QCheckBox("模块 3: 孤立物品反向建座 (--use-reverse-init) [对应 Group 4]")
        self.cb_anti = QCheckBox("模块 4: 边缘过滤与坐标防劫持 (--use-anti-interference) [对应 Group 5]")
        
        self.cb_spatial.setChecked(True)
        self.cb_memory.setChecked(True)
        self.cb_reverse.setChecked(True)
        self.cb_anti.setChecked(True)
        
        algo_layout.addWidget(self.cb_spatial)
        algo_layout.addWidget(self.cb_memory)
        algo_layout.addWidget(self.cb_reverse)
        algo_layout.addWidget(self.cb_anti)
        
        conf_layout = QHBoxLayout()
        conf_label = QLabel("模型置信度阈值 (Conf-thres):")
        self.conf_spinbox = QDoubleSpinBox()
        self.conf_spinbox.setRange(0.01, 1.0)
        self.conf_spinbox.setSingleStep(0.05)
        self.conf_spinbox.setValue(0.10) 
        self.conf_spinbox.setMinimumHeight(30)
        conf_layout.addWidget(conf_label)
        conf_layout.addWidget(self.conf_spinbox)
        conf_layout.addStretch()
        
        algo_layout.addLayout(conf_layout)
        algo_group.setLayout(algo_layout)
        main_layout.addWidget(algo_group)

        # 控制按钮区域
        control_layout = QHBoxLayout()
        self.btn_run = QPushButton("▶ 开始检测")
        self.btn_run.setMinimumHeight(45)
        self.btn_run.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold; font-size: 15px;")
        self.btn_run.clicked.connect(self.start_detection)

        self.btn_stop = QPushButton("⏹ 中断当前检测")
        self.btn_stop.setMinimumHeight(45)
        self.btn_stop.setStyleSheet("background-color: #c62828; color: white; font-weight: bold; font-size: 15px;")
        self.btn_stop.clicked.connect(self.stop_detection)
        self.btn_stop.setEnabled(False)

        control_layout.addWidget(self.btn_run)
        control_layout.addWidget(self.btn_stop)
        main_layout.addLayout(control_layout)

        # 状态指示灯区域
        status_layout = QHBoxLayout()
        self.status_light = QLabel()
        self.status_light.setFixedSize(14, 14)
        self.set_indicator_idle() 
        self.status_text = QLabel("Status: Idle / 待机中")
        self.status_text.setFont(QFont("Segoe UI", 10, QFont.Bold))
        status_layout.addWidget(self.status_light)
        status_layout.addWidget(self.status_text)
        status_layout.addStretch() 
        main_layout.addLayout(status_layout)

        # 控制台输出区域
        console_label = QLabel("运行日志:")
        main_layout.addWidget(console_label)

        self.console_output = QTextEdit()
        self.console_output.setReadOnly(True)
        self.console_output.setStyleSheet("background-color: #0d1117; color: #00ff00; font-family: Consolas; font-size: 12px;")
        main_layout.addWidget(self.console_output)

    def set_indicator_idle(self):
        self.status_light.setStyleSheet("background-color: #555555; border-radius: 7px;")
        if hasattr(self, 'status_text'):
            self.status_text.setText("Status: Idle / 待机中")
            self.status_text.setStyleSheet("color: #aaaaaa;")

    def set_indicator_running(self):
        self.status_light.setStyleSheet("background-color: #00ff00; border-radius: 7px; border: 1px solid #ffffff;")
        self.status_text.setText("Status: Running / 检测进行中...")
        self.status_text.setStyleSheet("color: #00ff00;")

    def select_video(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择检测视频", "", "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)", options=options)
        
        if file_path:
            self.video_path = file_path
            self.file_label.setText(file_path)
            self.append_to_console(f"[System] 已选择视频: {self.video_path}")

    def start_detection(self):
        if not self.video_path:
            self.append_to_console("[Error] 请先导入本地视频！")
            return
        
        if not os.path.exists("yolov7.pt"):
            self.append_to_console("[Error] 未找到 yolov7.pt 权重文件，请确保它在根目录中！")
            return

        conf_thres = self.conf_spinbox.value()
        
        extra_flags = ""
        if self.cb_spatial.isChecked(): extra_flags += " --use-spatial-match"
        if self.cb_memory.isChecked():  extra_flags += " --use-memory"
        if self.cb_reverse.isChecked(): extra_flags += " --use-reverse-init"
        if self.cb_anti.isChecked():    extra_flags += " --use-anti-interference"
        
        cmd = (f'python detect_and_track.py --weights yolov7.pt '
               f'--source "{self.video_path}" --conf-thres {conf_thres} '
               f'--classes 0 56 24 26 39 41 63 64 66 67 73 '
               f'--name "YOLOV7_GUI_Run" --view-img{extra_flags}')
        
        self.append_to_console(f"\n[System] 正在启动检测...\n执行指令: {cmd}\n")
        
        self.btn_run.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.set_indicator_running()

        self.thread = DetectionThread(cmd)
        self.thread.output_signal.connect(self.append_to_console)
        self.thread.finished_signal.connect(self.on_detection_finished)
        self.thread.start()

    def stop_detection(self):
        if hasattr(self, 'thread'):
            self.thread.stop()
            self.thread.wait() # 确保线程完全死透
            
        self.append_to_console("\n[System] 已强制中断当前检测视频，所有进程已清理完毕！您可以更改配置后重新开始。")
        
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.set_indicator_idle() 

    def on_detection_finished(self, is_natural):
        # 只有视频正常播完，才会触发“自然结束”的提示，防止和强制中断的日志打架
        if is_natural:
            self.btn_run.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.set_indicator_idle()
            self.append_to_console("\n[System] 检测任务自然结束。")

    def append_to_console(self, text):
        self.console_output.append(text)
        scrollbar = self.console_output.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

if __name__ == '__main__':
    app = QApplication(sys.argv)
    font = QFont("Microsoft YaHei", 10)
    app.setFont(font)
    apply_stylesheet(app, theme='dark_teal.xml')
    gui = LibrarySeatGUI()
    gui.show()
    sys.exit(app.exec_())
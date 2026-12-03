# CGA-IBVS for UR5

核心算法、控制器、运行示例及 CoppeliaSim 仿真运行文件。
Core algorithm, controller, example, and CoppeliaSim runtime.

## 文件 / Files

| 文件 | 用途 |
| --- | --- |
| `cga_ibvs_sim/core/ga41.py` | 自建 G(4,1) 几何代数运算 |
| `cga_ibvs_sim/core/features.py` | CGA 与极坐标直线特征及解析雅可比 |
| `cga_ibvs_sim/core/controller.py` | 滑模控制、滤波、阻尼求解及速度限幅 |
| `cga_ibvs_sim/core/se3.py` | 空间运算辅助函数 |
| `examples/core_demo.py` | 不依赖仿真器的核心计算示例 |
| `scene/ur5_line_ibvs.ttt` | UR5 仿真场景 |
| `robot_backend*.py` | 仿真接口、状态读取及执行器控制 |
| `main.py`, `experiment.py` | 实验运行和 CSV 数据记录 |
| `run.py`, `run.ps1` | 仿真启动程序 |
| `config.json` | 控制参数及五组初始条件 |
| `requirements.txt` | 仿真 Python 依赖 |

## 核心示例 / Core example

在本文件夹打开终端，安装 NumPy 后运行（无需 CoppeliaSim）：
Run from this directory; no simulator is needed:

```bash
python -m pip install numpy==2.2.6
python examples/core_demo.py
```

示例输出单条直线的二维误差及 2×6 交互矩阵。

## 仿真 / Simulation

原仿真环境为 Ubuntu 22.04、Python 3.10、CoppeliaSim Edu 4.9.0 rev6。
Windows 通过 WSL2/Ubuntu 22.04 运行，图形模式需要 WSLg 或有效显示环境。
仿真器需另行安装，本文件夹只包含场景及接口代码。

Original environment: Ubuntu 22.04, Python 3.10, CoppeliaSim Edu 4.9.0 rev6.
On Windows, use WSL2/Ubuntu 22.04. Install CoppeliaSim separately.

在 Ubuntu/WSL 终端进入本文件夹后执行：

```bash
python3.10 -m venv .venv-sim
source .venv-sim/bin/activate
python -m pip install -r requirements.txt
python -B run.py simulate --coppeliasim-dir /path/to/CoppeliaSim
```

将 `/path/to/CoppeliaSim` 替换为包含 `coppeliaSim.sh` 的安装目录。
加 `--trials 1` 可仅运行第一组初始条件下的两种方法；
加 `--headless` 可隐藏仿真器窗口。

Windows PowerShell 可在完成上述 WSL 环境安装后使用：

```powershell
.un.ps1 simulate --coppeliasim-dir /path/to/CoppeliaSim
```

默认 WSL 发行版为 `Ubuntu-22.04`，可用环境变量 `CGA_WSL_DISTRO` 指定。

默认配置对两种直线表示分别运行五组初始条件，采样周期 0.05 s，每组 20 s。
控制参数为 Λ=0.8I₈、K=0.5I₈、边界层厚度 0.25、阻尼 μ=0.05（正则项为 μ²）。
初始关节角单位为度；目标位姿为 [x,y,z,qx,qy,qz,qw]，位置单位为米。

结果保存到 `outputs/<时间戳>/`，包括逐步数据、每组结果和汇总 CSV。
本版移除了绘图程序和第三方库数值对比材料，核心算法、控制器、场景、
仿真接口及原实验参数保持不变。

Outputs are CSV files under `outputs/<timestamp>/`. Plotting and offline
third-party comparison materials are omitted; the core algorithm, controller,
scene, simulation interface, and original experimental parameters are unchanged.

# Unitree RL Gym —— 代码仓库全面解析

> 本文档对 `unitree_rl_gym` 仓库的文件结构、核心代码作用、环境依赖、复现方法以及建议学习路径进行系统性梳理，帮助你快速、全面地理解整个项目。

---

## 目录

1. [项目概述](#1-项目概述)
2. [文件结构解析](#2-文件结构解析)
3. [核心代码作用详解](#3-核心代码作用详解)
4. [环境依赖](#4-环境依赖)
5. [完整复现方法（Train → Play → Sim2Sim → Sim2Real）](#5-完整复现方法)
6. [建议学习路径](#6-建议学习路径)

---

## 1. 项目概述

`unitree_rl_gym` 是宇树科技（Unitree Robotics）基于强化学习（Reinforcement Learning，RL）实现足式机器人运动控制的开源项目，支持以下四款机器人：

| 机器人 | 类型 | 自由度（腿部） |
|--------|------|---------------|
| Go2    | 四足机器狗 | 12 |
| H1     | 人形机器人 | 10（腿部） |
| H1_2   | 人形机器人（升级版） | 12（腿部） |
| G1     | 人形机器人 | 12 |

**核心流程**（完整的 Sim-to-Real 管线）：

```
训练（Isaac Gym）→ 验证（Play）→ 仿真迁移（Mujoco Sim2Sim）→ 实物部署（Sim2Real）
```

该项目以 [legged_gym](https://github.com/leggedrobotics/legged_gym) 为基础框架，使用 [rsl_rl](https://github.com/leggedrobotics/rsl_rl) 中的 PPO 算法进行训练，并提供 Mujoco 和真实机器人（通过 unitree_sdk2py）的部署接口。

---

## 2. 文件结构解析

```
unitree_rl_gym/
│
├── README.md                  # 英文主文档（快速上手指南）
├── README_zh.md               # 中文主文档
├── setup.py                   # Python 包安装配置，声明依赖项
├── LICENSE                    # BSD-3-Clause 开源协议
│
├── doc/                       # 详细安装配置文档
│   ├── setup_en.md            # 英文安装指南
│   └── setup_zh.md            # 中文安装指南
│
├── legged_gym/                # 核心训练框架（主要修改区域）
│   ├── __init__.py            # 定义 LEGGED_GYM_ROOT_DIR 路径常量
│   ├── envs/                  # 仿真环境定义
│   │   ├── __init__.py        # 注册所有任务（go2/h1/h1_2/g1）
│   │   ├── base/              # 基础环境（所有机器人的父类）
│   │   │   ├── base_config.py         # 基础配置基类
│   │   │   ├── base_task.py           # Isaac Gym 任务基类（环境初始化/步进循环）
│   │   │   ├── legged_robot.py        # 足式机器人核心逻辑（奖励/观测/地形/重置等）
│   │   │   └── legged_robot_config.py # 足式机器人默认配置 + PPO 超参数配置
│   │   ├── go2/               # Go2 四足机器狗（仅配置，使用基础 LeggedRobot 类）
│   │   │   └── go2_config.py
│   │   ├── h1/                # H1 人形机器人
│   │   │   ├── h1_env.py      # 自定义奖励函数、观测计算
│   │   │   └── h1_config.py   # H1 专属参数（关节角度、PD 增益、奖励权重）
│   │   ├── h1_2/              # H1_2 升级版人形机器人
│   │   │   ├── h1_2_env.py
│   │   │   ├── h1_2_config.py
│   │   │   └── README.md
│   │   └── g1/                # G1 人形机器人
│   │       ├── g1_env.py
│   │       └── g1_config.py
│   │
│   ├── scripts/               # 可执行脚本
│   │   ├── train.py           # 启动 PPO 训练
│   │   └── play.py            # 加载策略进行可视化验证并导出网络
│   │
│   └── utils/                 # 工具模块
│       ├── __init__.py        # 导出常用工具函数
│       ├── helpers.py         # 命令行参数解析、配置转换、模型路径管理
│       ├── task_registry.py   # 任务注册中心（管理环境类与配置的映射）
│       ├── logger.py          # 训练日志记录
│       ├── math.py            # 数学工具函数（角度归一化等）
│       ├── terrain.py         # 地形生成（平地/坡度/台阶/离散障碍等）
│       └── isaacgym_utils.py  # Isaac Gym 专用工具（四元数转欧拉角等）
│
├── deploy/                    # 部署模块（Sim2Sim + Sim2Real）
│   ├── pre_train/             # 预训练模型（可直接使用）
│   │   ├── g1/motion.pt
│   │   ├── h1/motion.pt
│   │   └── h1_2/motion.pt
│   │
│   ├── deploy_mujoco/         # Sim2Sim：在 Mujoco 中验证策略
│   │   ├── deploy_mujoco.py   # 主程序（加载策略 + Mujoco 仿真循环）
│   │   └── configs/           # 每个机器人的仿真参数
│   │       ├── g1.yaml
│   │       ├── h1.yaml
│   │       └── h1_2.yaml
│   │
│   └── deploy_real/           # Sim2Real：部署到真实机器人
│       ├── deploy_real.py     # 主程序（策略推理 + DDS 通信控制）
│       ├── config.py          # 配置文件解析类
│       ├── configs/           # 真实机器人参数配置
│       │   ├── g1.yaml
│       │   ├── h1.yaml
│       │   └── h1_2.yaml
│       ├── common/            # 公共辅助模块
│       │   ├── command_helper.py   # 构造电机控制指令
│       │   ├── remote_controller.py # 遥控器按键解析
│       │   └── rotation_helper.py  # IMU 旋转坐标变换
│       ├── cpp_g1/            # G1 的 C++ 部署示例（依赖 LibTorch）
│       │   ├── main.cpp
│       │   ├── Controller.h / .cpp
│       │   ├── CMakeLists.txt
│       │   └── ...
│       └── README.md / README.zh.md
│
└── resources/                 # 机器人物理模型资源
    └── robots/
        ├── g1_description/    # G1 多种自由度配置（12/23/29 dof）
        │   ├── g1_12dof.urdf  # 用于 Isaac Gym 训练的 URDF
        │   ├── g1_12dof.xml   # 用于 Mujoco 仿真的 XML
        │   └── scene.xml      # Mujoco 场景文件（含地面）
        ├── h1/urdf/h1.urdf
        └── h1_2/              # H1_2 URDF/XML + 三维网格（STL 文件）
```

---

## 3. 核心代码作用详解

### 3.1 基础环境层（`legged_gym/envs/base/`）

#### `base_task.py` — Isaac Gym 任务基类

负责与 Isaac Gym 物理引擎交互的最底层封装：
- 创建仿真（`create_sim`）和渲染器（`viewer`）
- 初始化 PyTorch 张量缓冲区（obs、reward、reset、done）
- 提供 `step()` 和 `reset()` 接口，对接 `rsl_rl` 强化学习库

#### `legged_robot.py` — 足式机器人核心逻辑

这是整个训练框架最重要的文件，包含：

| 功能模块 | 主要方法 | 说明 |
|----------|----------|------|
| 环境初始化 | `_init_buffers()` | 分配机器人状态、关节位置/速度、接触力等张量 |
| 仿真步进 | `step(actions)` | 执行动作 → 物理仿真 → 计算下一帧观测和奖励 |
| 奖励计算 | `_reward_*()` 系列 | 跟踪速度、姿态、扭矩惩罚、碰撞惩罚等 |
| 观测计算 | `compute_observations()` | 拼接角速度、重力投影、速度指令、关节状态等 |
| 地形管理 | `_create_envs()` | 加载 URDF、生成地形、排列多环境 |
| 重置机制 | `reset_idx(env_ids)` | 随机初始化位姿，进行课程学习的关卡调度 |
| 域随机化 | `_push_robots()` 等 | 随机摩擦力、加载质量、随机推力，增强鲁棒性 |

**观测向量结构**（以 G1/H1_2 为例，共 47 维）：

```
[0:3]   角速度 (3)              ← IMU 陀螺仪
[3:6]   重力投影向量 (3)         ← 姿态信息
[6:9]   速度指令 (3)             ← x/y 线速度 + 偏航角速度
[9:21]  关节位置偏差 (12)         ← 当前位置 - 默认位置
[21:33] 关节速度 (12)
[33:45] 上一帧动作 (12)
[45:47] 步态相位 sin/cos (2)     ← 编码步态节律
```

#### `legged_robot_config.py` — 配置系统

采用嵌套类（nested class）结构定义所有超参数，分为两个主配置类：

- **`LeggedRobotCfg`**：环境配置（地形、指令范围、PD 增益、奖励权重、噪声、域随机化等）
- **`LeggedRobotCfgPPO`**：PPO 算法配置（网络结构、学习率、折扣因子、LSTM 参数等）

---

### 3.2 机器人专属环境（`legged_gym/envs/{robot}/`）

每个机器人子目录包含：
- `{robot}_config.py`：继承 `LeggedRobotCfg`/`LeggedRobotCfgPPO`，覆盖特定参数（如默认关节角度、URDF 路径、PD 增益、奖励权重）
- `{robot}_env.py`（H1/H1_2/G1 有，Go2 没有）：继承 `LeggedRobot`，覆盖以下方法：
  - `compute_observations()`：定制观测向量（含步态相位 sin/cos）
  - `_reward_contact()`：基于步态相位的接触奖励
  - `_reward_feet_swing_height()`：摆腿高度奖励（目标 0.08m）
  - `_reward_contact_no_vel()`：惩罚接触时的脚部速度
  - `_reward_hip_pos()`：惩罚髋关节偏转（保持直行）

**Go2 使用基类 `LeggedRobot` 而不需要子类**，因为四足狗的动作空间和人形机器人不同，基类中的默认观测足够适用。

---

### 3.3 训练与验证脚本

#### `legged_gym/scripts/train.py`

```python
env = task_registry.make_env(name=args.task, args=args)
ppo_runner = task_registry.make_alg_runner(env=env, name=args.task, args=args)
ppo_runner.learn(num_learning_iterations=train_cfg.runner.max_iterations)
```

流程：任务注册中心创建环境 → 创建 OnPolicyRunner（PPO）→ 开始迭代学习，保存模型到 `logs/<experiment_name>/`。

#### `legged_gym/scripts/play.py`

- 减少环境数量（最多 100 个），关闭噪声和域随机化，开启实时步进模式
- 加载已训练模型，循环推理并渲染可视化
- **自动导出 Actor 网络**为 TorchScript（`.pt`）格式，用于后续 Sim2Sim 或 Sim2Real 部署

---

### 3.4 任务注册系统（`legged_gym/utils/task_registry.py`）

```python
task_registry.register("g1", G1Robot, G1RoughCfg(), G1RoughCfgPPO())
```

`TaskRegistry` 维护任务名称到（环境类、环境配置、训练配置）三元组的映射，`make_env()` 和 `make_alg_runner()` 根据任务名称实例化对应对象，支持命令行参数覆盖配置。

---

### 3.5 Sim2Sim 部署（`deploy/deploy_mujoco/deploy_mujoco.py`）

在 Mujoco 仿真器中运行 Isaac Gym 训练好的策略，验证跨仿真器泛化能力：

1. 读取 YAML 配置（模型路径、XML 路径、控制频率、PD 增益等）
2. 加载 Mujoco 机器人模型（`.xml`）和 TorchScript 策略（`.pt`）
3. 仿真循环：每 `control_decimation` 步执行一次策略推理
4. 构造与训练时**完全相同结构**的观测向量（47 维），输出关节目标角度
5. 通过 PD 控制器（`pd_control`）将目标角度转化为关节力矩

---

### 3.6 Sim2Real 部署（`deploy/deploy_real/deploy_real.py`）

通过 `unitree_sdk2py` DDS 通信协议将策略部署到真实机器人：

**安全启动流程**（三阶段防护）：
1. **零力矩状态**：先进入阻尼状态，等待手柄 `Start` 按键
2. **移动到默认姿态**：2秒内平滑插值到标准站立姿态
3. **默认姿态保持**：等待手柄 `A` 按键确认，再开始策略控制

**控制循环（50Hz）**：
- 读取 IMU 数据（四元数 + 角速度），必要时进行坐标系变换（H1/H1_2 需将 IMU 数据从躯干坐标系转换到骨盆坐标系）
- 读取各关节电机状态（位置、速度）
- 构造 47 维观测向量（与训练时完全对齐）
- 调用 PyTorch 策略推理（`.pt` 模型）
- 发送低级电机指令（目标位置 + PD 增益）

---

### 3.7 配置文件体系（YAML）

所有部署配置均以 YAML 格式存储，关键字段如下：

```yaml
# Mujoco / 真实机器人通用字段
policy_path: 模型路径
kps / kds: 各关节 PD 比例/微分增益列表
default_angles: 默认关节角度（弧度）
ang_vel_scale: 0.25        # 角速度归一化系数
dof_pos_scale: 1.0         # 关节位置归一化系数
dof_vel_scale: 0.05        # 关节速度归一化系数
action_scale: 0.25         # 动作缩放（目标角 = action * scale + default）
cmd_scale: [2.0, 2.0, 0.25] # 速度指令归一化
num_actions: 12
num_obs: 47

# 仅真实部署
msg_type: "hg"             # 机器人通信协议类型（hg=G1/H1_2, go=H1）
imu_type: "pelvis"         # IMU 安装位置
max_cmd: [0.8, 0.5, 1.57]  # 遥控器最大速度指令
```

---

## 4. 环境依赖

### 4.1 硬件要求

| 需求项 | 最低要求 | 推荐配置 |
|--------|----------|----------|
| 操作系统 | Ubuntu 18.04 | Ubuntu 20.04 / 22.04 |
| GPU | Nvidia GPU（训练必需） | RTX 3090 及以上 |
| GPU 驱动 | 470+ | 525+ |
| CUDA | 11.x | 12.1 |

> **注意**：Isaac Gym 仅支持 Linux + Nvidia GPU，不支持 CPU 训练（效率极低）。

### 4.2 软件依赖全景

```
Python 3.8（推荐使用 Conda 虚拟环境）
│
├── PyTorch 2.3.1 + CUDA 12.1          ← 神经网络推理/训练
├── Isaac Gym (Preview 4)               ← 高速 GPU 并行仿真（训练阶段）
│   └── 从 Nvidia 官网手动下载安装
├── rsl_rl v1.0.2                       ← PPO 算法实现（OnPolicyRunner）
│   └── git clone + pip install -e .
│
├── mujoco == 3.2.3                     ← Sim2Sim 仿真器
├── numpy == 1.20                       ← 数值计算
├── matplotlib                          ← 可视化（日志绘图）
├── tensorboard                         ← 训练曲线可视化
├── pyyaml                              ← 配置文件解析
│
└── unitree_sdk2_python（可选）          ← 真实机器人通信（仅 Sim2Real 需要）
    └── git clone + pip install -e .
```

### 4.3 各阶段所需依赖汇总

| 阶段 | 必须依赖 | 可选依赖 |
|------|----------|----------|
| 训练（Train） | Isaac Gym, rsl_rl, PyTorch, numpy | tensorboard |
| 验证（Play） | Isaac Gym, rsl_rl, PyTorch | - |
| Sim2Sim（Mujoco） | mujoco 3.2.3, PyTorch, pyyaml | - |
| Sim2Real（真实机器人） | PyTorch, unitree_sdk2_python, pyyaml | - |

---

## 5. 完整复现方法

### 步骤一：安装环境

```bash
# 1. 创建 Conda 环境
conda create -n unitree-rl python=3.8
conda activate unitree-rl

# 2. 安装 PyTorch（需匹配 CUDA 版本）
conda install pytorch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 pytorch-cuda=12.1 -c pytorch -c nvidia

# 3. 安装 Isaac Gym（从 Nvidia 官网下载后解压）
cd isaacgym/python && pip install -e .
# 验证：cd examples && python 1080_balls_of_solitude.py

# 4. 安装 rsl_rl v1.0.2
git clone https://github.com/leggedrobotics/rsl_rl.git
cd rsl_rl && git checkout v1.0.2 && pip install -e .

# 5. 安装本仓库
cd unitree_rl_gym && pip install -e .
```

---

### 步骤二：训练（Train）

```bash
# 以 G1 为例（支持 go2 / h1 / h1_2 / g1）
python legged_gym/scripts/train.py --task=g1

# 常用参数
python legged_gym/scripts/train.py \
    --task=g1 \
    --headless \            # 无界面模式，训练速度更快
    --num_envs=4096 \       # 并行环境数（默认 4096）
    --max_iterations=10000  # 最大训练迭代数

# 模型保存路径：logs/g1/<日期时间>_<run_name>/model_<iteration>.pt
```

**训练监控**（使用 TensorBoard）：
```bash
tensorboard --logdir logs/g1
```

---

### 步骤三：验证（Play）

```bash
# 可视化策略，同时导出 TorchScript 模型
python legged_gym/scripts/play.py --task=g1

# 导出的模型路径：logs/g1/exported/policies/policy_lstm_1.pt
```

---

### 步骤四：Sim2Sim（Mujoco）

```bash
# 使用预训练模型
python deploy/deploy_mujoco/deploy_mujoco.py g1.yaml

# 使用自训练模型：修改 deploy/deploy_mujoco/configs/g1.yaml 中的 policy_path
# policy_path: "logs/g1/exported/policies/policy_lstm_1.pt"

# 支持 g1.yaml / h1.yaml / h1_2.yaml
```

---

### 步骤五：Sim2Real（真实机器人部署，可选）

> ⚠️ 在连接真实机器人前，请确保机器人处于调试模式（debug mode），参考 `deploy/deploy_real/README.md`。

```bash
# 安装真实机器人通信库
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
cd unitree_sdk2_python && pip install -e .

# 运行部署（需以太网连接机器人）
python deploy/deploy_real/deploy_real.py {网卡名称} g1.yaml
# 例：python deploy/deploy_real/deploy_real.py enp3s0 g1.yaml

# 操作流程：
# 1. 机器人进入零力矩状态 → 按手柄 Start 键
# 2. 机器人平滑移动到默认站立姿态（2秒）
# 3. 按手柄 A 键 → 开始 RL 策略控制
# 4. 左摇杆：前后/左右移动，右摇杆左右：偏航控制
# 5. 按 Select 键退出，机器人进入阻尼状态
```

---

### 快速验证（使用预训练模型跳过训练）

如果只想验证 Sim2Sim 效果而不训练：

```bash
# 预训练模型已包含在仓库中
python deploy/deploy_mujoco/deploy_mujoco.py g1.yaml  # G1
python deploy/deploy_mujoco/deploy_mujoco.py h1.yaml  # H1
python deploy/deploy_mujoco/deploy_mujoco.py h1_2.yaml # H1_2
```

---

## 6. 建议学习路径

按照以下顺序逐步深入，可以从整体到细节、从理论到实践高效掌握整个项目：

### 阶段一：了解背景与框架（1-2 天）

**目标**：理解项目总体架构和 RL 在机器人控制中的应用

1. 阅读 `README.md` 了解整体流程（Train → Play → Sim2Sim → Sim2Real）
2. 了解 **PPO 算法**基本原理（策略梯度、Actor-Critic、Clipped Objective）
3. 了解 **Isaac Gym** 的并行仿真设计（GPU 向量化环境）
4. 浏览 `legged_gym/envs/base/legged_robot_config.py`，了解配置系统结构

---

### 阶段二：理解训练环境（2-3 天）

**目标**：读懂训练环境的核心逻辑

5. 阅读 `legged_gym/envs/base/base_task.py`：Isaac Gym 任务基类
6. 重点阅读 `legged_gym/envs/base/legged_robot.py`：
   - `_init_buffers()`：理解状态空间
   - `compute_observations()`：理解观测向量组成
   - `_reward_*()` 系列：理解奖励函数设计
   - `_create_envs()`：了解多环境并行
   - `reset_idx()`：了解课程学习
7. 阅读 `legged_gym/envs/g1/g1_env.py` 和 `g1_config.py`：了解 G1 专属定制
8. 运行训练：`python legged_gym/scripts/train.py --task=g1 --headless`

---

### 阶段三：掌握训练与验证流程（1-2 天）

**目标**：能够独立运行训练、调参和验证

9. 阅读 `legged_gym/scripts/train.py` 和 `play.py`
10. 阅读 `legged_gym/utils/task_registry.py`：理解任务注册机制
11. 阅读 `legged_gym/utils/helpers.py`：理解命令行参数和模型路径管理
12. 运行 Play 并观察可视化效果，理解 TorchScript 导出

---

### 阶段四：理解 Sim2Sim 迁移（1 天）

**目标**：理解跨仿真器的观测对齐

13. 阅读 `deploy/deploy_mujoco/configs/g1.yaml`：对比训练配置，理解参数对应关系
14. 仔细阅读 `deploy/deploy_mujoco/deploy_mujoco.py`：
    - 观测向量构造是否与训练时一致（关键：归一化系数、向量顺序）
    - PD 控制器实现
    - 步态相位的计算方式
15. 运行 Mujoco Sim2Sim：`python deploy/deploy_mujoco/deploy_mujoco.py g1.yaml`

---

### 阶段五：理解 Sim2Real 部署（1-2 天，可选）

**目标**：理解真实机器人通信与安全控制

16. 阅读 `deploy/deploy_real/README.md`
17. 阅读 `deploy/deploy_real/config.py`：了解配置解析
18. 阅读 `deploy/deploy_real/common/rotation_helper.py`：理解 IMU 坐标变换
19. 阅读 `deploy/deploy_real/deploy_real.py`：理解三阶段安全启动和控制循环
20. （如有硬件条件）按文档说明进行实物部署测试

---

### 阶段六：自定义扩展（进阶）

**目标**：能够添加新机器人或新奖励函数

21. **添加新奖励函数**：在 `legged_robot.py` 或子类 `{robot}_env.py` 中添加 `_reward_xxx()` 方法，并在对应 Config 的 `rewards.scales` 中添加对应权重
22. **修改观测空间**：修改 `compute_observations()` 并同步更新 `_get_noise_scale_vec()` 和 Config 中的 `num_observations`
23. **添加新机器人**：
    - 在 `resources/robots/` 添加 URDF/XML 文件
    - 在 `legged_gym/envs/` 新建目录，创建 `{robot}_config.py` 和 `{robot}_env.py`
    - 在 `legged_gym/envs/__init__.py` 中注册
    - 添加对应的 `deploy/` 配置文件
24. **调整课程学习**：修改地形配置（`terrain_proportions`）和域随机化参数（`domain_rand`）

---

### 关键概念速查

| 概念 | 在代码中的体现 |
|------|---------------|
| 向量化环境 | `num_envs=4096`，所有操作使用 PyTorch 张量并行 |
| 奖励函数 | `legged_robot.py` 中 `_reward_*` 方法 + Config 中 `scales` 权重 |
| 课程学习 | `terrain.curriculum=True` + `_update_terrain_curriculum()` |
| 域随机化 | `domain_rand` 配置 + `_push_robots()` / `_randomize_*()` |
| 步态相位 | `sin/cos(2π * phase)` 编码在观测中，引导规则步态 |
| Sim-to-Real 对齐 | 训练/部署使用完全相同的归一化系数和观测结构 |
| PD 控制 | `action * action_scale + default_angles` → PD 控制器 → 力矩 |
| LSTM 策略 | `ActorCriticRecurrent`，处理部分可观测性（无线速度观测） |

---

*最后更新：2026-03-05*

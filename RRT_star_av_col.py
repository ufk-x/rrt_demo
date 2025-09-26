## 导入必要的库
from math import sqrt
import numpy as np
import random
import itertools
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt             # 绘图库
import matplotlib.patches as patches        # matplotlib几何图形补丁
import warnings
import time
PI = np.pi

# 定义2D机械臂类，包含正向运动学计算
class Manipulator():
    def __init__(self):
        # 机械臂链接长度：两段链接长度均为1
        self.l = np.array([1, 1]) # link lengths
        # 关节角度限制：第一关节[0, π]，第二关节[-π, 0]
        self.q_min = np.array([0, -PI])    # 关节角度下限
        self.q_max = np.array([PI, 0.])     # 关节角度上限
        self.danger_dist = 5 * 1e-2  # 定义安全距离

    # 定义机械臂的正向运动学
    def fk(self, q):
        """
        正向运动学函数：根据关节角度计算机械臂各关节的笛卡尔坐标位置
        参数：
        q: 2x1数组，包含两个关节的角度
        返回：3x2数组，包含基座、第一关节和末端执行器的二维位置
        """
        x0 = np.zeros(2)  # 基座位置（原点）
        # 第一关节位置：基座 + 第一段链接的笛卡尔位置
        x1 = x0 + self.l[0] * np.array([np.cos(q[0]), np.sin(q[0])])
        # 末端执行器位置：第一关节 + 第二段链接的笛卡尔位置
        x2 = x1 + self.l[1] * np.array([np.cos(q[0] + q[1]), np.sin(q[0] + q[1])])
        return np.vstack((x0, x1, x2))  # 返回所有关节的位置

# 定义绘制机械臂的函数
def plotRobot(ax, robot, q, color='m'):
    """
    在给定坐标轴上绘制机械臂
    参数：
    ax: matplotlib坐标轴对象
    robot: Manipulator实例
    q: 关节角度数组
    color: 绘制颜色
    """
    # 通过正向运动学计算机械臂各关节位置
    positions = robot.fk(q)
    # 绘制机械臂链接线（黑色线条）
    ax.plot(positions[:,0], positions[:,1], 'k-', label='arm pos')
    # 绘制关节点（彩色圆圈，除基座外）
    ax.plot(positions[1:,0], positions[1:,1], color+'o', markersize=6)
    # 绘制机械臂周围危险区域
    for i in range(positions.shape[0]-1):
        p1 = positions[i]
        p2 = positions[i+1]
        # 为每个关节添加危险区域圆圈
        joint1_circle = patches.Circle(p1, robot.danger_dist, color='red', alpha=0.3)
        joint2_circle = patches.Circle(p2, robot.danger_dist, color='red', alpha=0.3)
        ax.add_patch(joint1_circle)
        ax.add_patch(joint2_circle)
        # 计算线段方向向量
        e12 = p2 - p1
        # 计算法向量（垂直于线段）
        n = np.array([-e12[1], e12[0]]) # 和e12点乘为0
        n = n / np.linalg.norm(n) * robot.danger_dist  # 归一化并缩放到安全距离大小
        # 计算线段两侧的平行线端点
        p1_left = p1 + n
        p1_right = p1 - n
        p2_left = p2 + n
        p2_right = p2 - n
        # 画出危险区域（用多边形填充）
        label = 'arm zone' if i==0 else None
        polygon = patches.Polygon([p1_left, p2_left, p2_right, p1_right], color='red', alpha=0.3,label=label)
        ax.add_patch(polygon)

"""创建机械臂实例并测试正向运动学"""
""" 测试绘图函数 """
# # 创建一个新的图形
# fig, ax = plt.subplots()

# # 创建机械臂和碰撞环境实例
# robot = Manipulator()           # 创建2D机械臂对象

# # 绘制机械臂
# q = [-PI/2, -PI/2]  # 修正：2自由度机械臂只需要2个角度
# plotRobot(ax, robot, q)

# # 显示图形
# ax.set_aspect('equal') # 设置坐标轴比例相等
# ax.grid() # 添加网格
# ax.legend() # 添加图例
# plt.show()

is_tested = 0
# 碰撞环境类：包含球形障碍物和工作空间边界
class CollisionEnvironment():
    def __init__(self,mp_danger_dist):
        # 球形障碍物的中心位置
        self.x = np.array([0.5, 0.5])
        # 球形障碍物的半径
        self.r = 0.1
        # 球形障碍物半径的平方（用于优化碰撞检测计算）
        self.r_sq = (self.r+mp_danger_dist)**2

        # 工作空间的边界限制
        self.x_min = np.array([-0.75, 0.])     # 工作空间最小边界
        self.x_max = np.array([1.5, 1.5])     # 工作空间最大边界

    def isCollision(self, pts):
        """
        检查线段是否与球形障碍物发生碰撞
        参数：
        pts: (n, 4)数组，每行包含一条线段的两个二维端点坐标
        返回：布尔数组，表示每条线段是否与障碍物碰撞
        """
        # 计算线段方向向量
        e12 = pts[:,2:] - pts[:,:2]
        # 从线段起点到障碍物中心的向量
        e1x = self.x - pts[:,:2]

        # 计算线段上距离障碍物中心最近点的参数λ（clip函数限制大小在0-1之间）
        e12_dot_e1x = np.sum(e12 * e1x, axis=1) # 压缩了列维度
        e12_dot_e12 = np.sum(e12**2, axis=1) # 压缩了列维度
        lam = np.clip(e12_dot_e1x / e12_dot_e12, 0, 1)

        # 计算线段上最近点到障碍物中心的距离平方
        lam = lam[:,np.newaxis]
        d_sq = np.sum((e1x - lam * e12)**2, axis=1)
        # 如果距离小于障碍物半径，则发生碰撞
        return d_sq < self.r_sq
    
    def isRobotCollision(self, pts):
        """
        检查机械臂当前配置是否与障碍物发生碰撞
        参数：
        pts: (n, 2)数组，机械臂运动学链上每个点的二维坐标
        返回：布尔值，表示是否发生碰撞
        """
        # 将机械臂关节连接线段格式化
        pts_ = np.empty((pts.shape[0]-1, 4)) # 创建一个形状为 (n-1, 4) 的空数组
        # np的切片操作，区间左闭右开
        pts_[:,:2] = pts[:-1]  # 线段起点
        pts_[:,2:] = pts[1:]   # 线段终点
        # np.any 用于判断数组中是否存在至少一个元素为 True。如果存在，则返回 True，否则返回 False
        return np.any(self.isCollision(pts_))
        
    def isTrajectoryCollision(self, pts):
        """
        检查轨迹是否与障碍物发生碰撞
        参数：
        pts: (k, n, 2)数组，k是时间步数，n是机械臂关节数，2是二维坐标
             每个矩阵代表机械臂的运动学链，每行是机械臂链上的一个二维点
        返回：长度为k的布尔数组，每个元素表示该时间步是否发生碰撞
        """
        # 将机械臂链段重构为线段格式进行碰撞检测
        pts_ = np.empty((pts.shape[0] * (pts.shape[1]-1), 4))
        pts_[:,:2] = pts[:,:-1].reshape(-1, 2)  # 线段起点
        pts_[:,2:] = pts[:,1:].reshape(-1, 2)   # 线段终点
        # 检测每个时间步的碰撞情况
        collisions_over_time = np.any(self.isCollision(pts_).reshape(pts.shape[0], pts.shape[1]-1), axis=1)
        return collisions_over_time
    
"""绘制碰撞环境的函数"""
def plotEnvironment(ax, env):
    """
    在给定的坐标轴上绘制碰撞环境
    参数：
    ax: matplotlib坐标轴对象
    env: CollisionEnvironment实例
    """
    # 设置坐标轴范围为工作空间边界
    # ax.set_xlim(env.x_min[0], env.x_max[0])
    # ax.set_ylim(env.x_min[1], env.x_max[1])
    ax.set_aspect('equal')  # 保持坐标轴比例一致
    # 添加红色半透明的圆形障碍物
    ax.add_patch(patches.Circle(env.x, env.r, facecolor='k', edgecolor='None', alpha=0.5,label='obstacle'))

"""创建碰撞环境实例并测试碰撞检测"""
# mp = Manipulator()  # 创建机械臂实例
# env = CollisionEnvironment(mp.danger_dist)  # 创建碰撞环境实例
# q = np.array([PI/4, PI/2])  # 定义关节角度

# # 画出关节位置和障碍物
# fig, ax = plt.subplots()
# plotRobot(ax, mp, q)  # 绘制机械臂
# plotEnvironment(ax, env)  # 绘制碰撞环境
# ax.grid()  # 添加网格
# ax.legend()  # 添加图例
# plt.title('Robot and Environment')
# plt.show()
# # 测试碰撞检测
# print("是否碰撞:", env.isRobotCollision(positions))

# 配置空间类
class ConfigureEnvironment():
    def __init__(self,robot,env,n1_samples,n2_samples):
        self.robot = robot
        self.env = env
        self.n1_samples = n1_samples
        self.n2_samples = n2_samples
        self.q1_samples = np.linspace(robot.q_min[0], robot.q_max[0], n1_samples)
        self.q2_samples = np.linspace(robot.q_min[1], robot.q_max[1], n2_samples)
        self.c_space = np.zeros((n1_samples, n2_samples), dtype=bool) # 初始化配置空间矩阵

    def update_c_space(self):
        """
        更新配置空间
        """
        for i in range(self.n1_samples):
            for j in range(self.n2_samples):
                q = np.array([self.q1_samples[i], self.q2_samples[j]])  # 当前关节配置
                X = self.robot.fk(q)               # 计算对应的笛卡尔空间位置

                # 检查关节限制约束
                if np.any(q <= self.robot.q_min) or np.any(q >= self.robot.q_max):
                    self.c_space[j,i] = 0  # 超出关节限制，标记为不可行
                # 检查工作空间边界约束
                elif np.any(X[:,0] < self.env.x_min[0]) or np.any(X[:,0] > self.env.x_max[0]) or np.any(X[:,1] < self.env.x_min[1]) or np.any(X[:,1] > self.env.x_max[1]):
                    self.c_space[j,i] = 0  # 超出工作空间，标记为不可行
                # 检查碰撞约束
                elif self.env.isRobotCollision(self.robot.fk(q)):
                    self.c_space[j,i] = 0  # 发生碰撞，标记为不可行
                else:
                    self.c_space[j,i] = 1  # 所有约束都满足，标记为可行

    def plot_c_space(self, ax):
        """
        绘制配置空间
        参数：
        ax: matplotlib坐标轴对象
        """
        ax.imshow(self.c_space, extent=(self.robot.q_min[0], self.robot.q_max[0], self.robot.q_min[1], self.robot.q_max[1]), origin='lower', cmap='gray',alpha=0.3)
        ax.set_xlabel('Joint 1 (rad)')
        ax.set_ylabel('Joint 2 (rad)')
        ax.set_title('Configuration Space')
        ax.grid(False)  # 关闭网格以避免干扰图像

        # plt.figure(figsize=(8, 6))
        # plt.imshow(c_space, extent=(robot.q_min[0], robot.q_max[0], robot.q_min[1], robot.q_max[1]), origin='lower', cmap='gray')
        # plt.colorbar(label='Feasibility (1=feasible, 0=infeasible)')
        # plt.xlabel('Joint 1 Angle (rad)')
        # plt.ylabel('Joint 2 Angle (rad)')
        # plt.title('Configuration Space Feasibility Map')
        # plt.grid()
        # plt.show()

    def isPathFeasibleWithCSpace(self,q_start, q_end, num_samples=100):
        """
        使用预计算的配置空间可行性矩阵检查路径可行性（更高效的方法）
        
        参数：
        q_start: 起始关节配置 (2,)
        q_end: 目标关节配置 (2,)
        c_space: 配置空间可行性矩阵
        robot: 机械臂对象（用于获取关节限制）
        num_samples: 路径上采样点数量

        返回：
        bool: 路径是否完全可行
        """
        # 在两点间进行线性插值采样
        for i in range(num_samples + 1):
            t = i / num_samples
            q = q_start + t * (q_end - q_start)

            # 检查关节限制
            if np.any(q < self.robot.q_min) or np.any(q > self.robot.q_max):
                return False

            # 将关节角度映射到配置空间矩阵的索引
            # 注意：需要确保索引在有效范围内
            i_idx = int((q[0] - self.robot.q_min[0]) / (self.robot.q_max[0] - self.robot.q_min[0]) * (self.c_space.shape[1] - 1))
            j_idx = int((q[1] - self.robot.q_min[1]) / (self.robot.q_max[1] - self.robot.q_min[1]) * (self.c_space.shape[0] - 1))

            # 边界检查
            i_idx = max(0, min(self.c_space.shape[1] - 1, i_idx))
            j_idx = max(0, min(self.c_space.shape[0] - 1, j_idx))

            # 检查该点在配置空间中是否可行
            if self.c_space[j_idx, i_idx] == 0:
                return False

        return True

# 创建机械臂和碰撞环境实例
# mp = Manipulator()  # 创建机械臂实例
# env = CollisionEnvironment(mp.danger_dist)  # 创建碰撞环境实例
# # 创建配置空间实例
# c_env = ConfigureEnvironment(mp, env, n1_samples=100, n2_samples=100)
# c_env.update_c_space()  # 更新配置空间
# # 绘制配置空间
# fig, ax = plt.subplots()
# c_env.plot_c_space(ax)
# plt.show()

# ===== 第三部分：RRT*算法核心函数定义 =====
print("\n步骤3：定义RRT*算法核心函数...")

# 定义起点和终点坐标
x0 = PI/2   # 起点的x坐标
y0 = -7*PI/8   # 起点的y坐标
xn = 3*PI/8   # 终点的x坐标
yn = -5*PI/8   # 终点的y坐标

t = 0.05    # 每次扩展的距离步长（减小步长以提高成功率）
# 初始化RRT*树的节点列表
# 每个节点存储格式：[当前x, 当前y, 父节点x, 父节点y, 从起点到当前节点的总成本]
tree_list = []
tree_list.append([x0, y0, x0, y0, 0])  # 将起点加入树中，父节点设为自己，成本为0

def product_rand(tree_list, goal_bias=0.1, goal_point=None):
    """
    在工作空间中随机生成一个采样点，支持目标偏向采样
    
    参数:
        tree_list: 当前RRT*树的节点列表
        goal_bias: 目标偏向概率 (0.0 - 1.0)
        goal_point: 目标点坐标 [x, y]
    
    返回:
        xrand: 随机采样点坐标 [x, y]
    """
    
    # 目标偏向采样：有一定概率直接选择目标点
    if goal_point is not None and random.random() < goal_bias:
        return goal_point
    
    # 在连续的配置空间中进行随机采样，而不是离散的整数格点
    max_attempts = 100
    attempts = 0
    
    while attempts < max_attempts:
        # 在配置空间范围内生成连续的随机点
        x_rand = random.uniform(robot.q_min[0], robot.q_max[0])
        y_rand = random.uniform(robot.q_min[1], robot.q_max[1])
        xrand = [x_rand, y_rand]
        
        # 检查是否与现有节点过于接近（避免重复）
        too_close = False
        if len(tree_list) > 0:
            tree_array = np.array(tree_list)
            for node in tree_array[:, 0:2]:
                if sqrt((xrand[0] - node[0])**2 + (xrand[1] - node[1])**2) < 0.05:
                    too_close = True
                    break
        
        if not too_close:
            return xrand
            
        attempts += 1
    
    # 如果多次尝试都失败，返回一个基本的随机点
    x_rand = random.uniform(robot.q_min[0], robot.q_max[0])
    y_rand = random.uniform(robot.q_min[1], robot.q_max[1])
    return [x_rand, y_rand]


def product_near(tree_list, xrand):
    """
    在RRT*树中找到距离随机采样点最近的节点
    
    参数:
        tree_list: 当前RRT*树的节点列表
        xrand: 随机采样点坐标 [x, y]
    
    返回:
        xnear: 树中最近节点的坐标 [x, y]
    """
    m = np.inf  # 初始化最小距离为无穷大
    xnear = None
    
    # 遍历树中的每个节点
    for i in range(0, len(tree_list)):
        # 计算欧几里得距离（sqrt(Δx² + Δy²)）
        distance = sqrt((tree_list[i][0] - xrand[0]) ** 2 + (tree_list[i][1] - xrand[1]) ** 2)
        
        # 如果发现更近的节点，更新最近节点
        if distance < m:
            m = distance
            xnear = [tree_list[i][0], tree_list[i][1]]
    
    return xnear


def decide_direction(xrand, xnear, t):
    """
    从最近节点向随机采样点方向扩展固定步长
    
    参数:
        xrand: 随机采样点坐标 [x, y]
        xnear: 最近节点坐标 [x, y]
        t: 扩展步长
    
    返回:
        xnew: 新扩展节点的坐标 [x, y]
    """
    # 计算两点间的欧几里得距离
    z_value = sqrt((xnear[0] - xrand[0]) ** 2 + (xnear[1] - xrand[1]) ** 2)
    
    # 防止除零错误
    if z_value == 0:
        return xnear
    
    # 计算方向向量的单位向量分量
    cos_value = (xrand[0] - xnear[0]) / z_value  # x方向的单位向量
    sin_value = (xrand[1] - xnear[1]) / z_value  # y方向的单位向量
    
    # 在该方向上扩展步长t得到新节点
    xnew = [xnear[0] + t * cos_value, xnear[1] + t * sin_value]
    
    return xnew


def check_collision(xnear, xnew):
    """
    检查从xnear到xnew的路径是否与障碍物碰撞
    
    参数:
        xnear: 起始节点坐标 [x, y]
        xnew: 目标节点坐标 [x, y]
    
    返回:
        bool: True表示有碰撞，False表示无碰撞
    """
    # 使用配置空间的碰撞检测函数
    return not c_env.isPathFeasibleWithCSpace(np.array(xnear), np.array(xnew), num_samples=10)    


def getNewParent(tree_list, t, xnew):
    """
    RRT*重写函数：为新节点选择最优父节点
    
    参数:
        tree_list: 当前树的节点列表
        t: 扩展步长
        xnew: 新节点坐标 [x, y]
    
    返回:
        更新后的树列表
    
    功能:
        - 在新节点周围寻找候选父节点
        - 选择能提供最小成本的父节点
        - 这是RRT*算法的关键优化步骤
    """
    candidate_parent_of_xnew = []
    is_get_new_parent = False
    
    # 遍历整个树，寻找候选父节点
    for i in range(0, len(tree_list)):
        # 计算到新节点的距离
        distance = sqrt((xnew[0] - tree_list[i][0]) ** 2 + (xnew[1] - tree_list[i][1]) ** 2)
        
        # 如果距离在阈值内且不是同一个点
        if distance < 1.5 * t and (xnew[0] != tree_list[i][0] or xnew[1] != tree_list[i][1]):
            # 检查连接是否会碰撞
            if not check_collision([tree_list[i][0], tree_list[i][1]], xnew):
                # 计算通过该节点的总成本
                total_cost = tree_list[i][4] + distance
                candidate_parent_of_xnew.append([tree_list[i][0], tree_list[i][1], total_cost])
    
    # 如果有候选父节点，选择成本最小的
    if candidate_parent_of_xnew:
        candidate_parent_of_xnew = np.array(candidate_parent_of_xnew)
        # 找到成本最小的父节点
        min_cost_idx = np.argmin(candidate_parent_of_xnew[:, 2])
        parent_point = candidate_parent_of_xnew[min_cost_idx]
        
        # 将新节点添加到树中
        tree_list.append([xnew[0], xnew[1], parent_point[0], parent_point[1], parent_point[2]]) # parent_point[2]是到xnew的代价（在这里是走过的路程）
        is_get_new_parent = True
    else:
        # 如果没有合适的候选父节点，则直接返回
        # 在函数外会使用已经得到的xnear作为父节点
        is_get_new_parent = False

    return tree_list,is_get_new_parent


def random_relink(tree_list, t, xnew):
    """
    RRT*重连接函数：优化新节点周围其他节点的连接
    
    参数:
        tree_list: 当前树的节点列表
        t: 扩展步长  
        xnew: 新添加的节点坐标 [x, y]
    
    返回:
        优化后的树列表
    
    功能:
        - 检查是否可以通过新节点降低其他节点的成本
        - 重新连接能够获得更低成本的节点
        - 这是RRT*算法的另一个关键优化步骤
    """
    tree_list = np.array(tree_list)
    
    # 找到新节点在树中的索引和成本
    # 假如xnew和以前的某个xnew已经存在于tree_list中，则会有非-1的索引
    xnew_idx = -1
    xnew_cost = 0
    for i in range(len(tree_list)):
        if abs(tree_list[i, 0] - xnew[0]) < 0.001 and abs(tree_list[i, 1] - xnew[1]) < 0.001:
            xnew_idx = i
            xnew_cost = tree_list[i, 4]
            break
    
    if xnew_idx == -1:
        return tree_list.tolist()
    
    # 遍历树中的所有节点
    for i in range(0, len(tree_list)):
        # 跳过新节点自己和起点
        if i == xnew_idx or i == 0:
            continue
            
        # 计算到新节点的距离
        distance_to_xnew = sqrt((xnew[0] - tree_list[i, 0]) ** 2 + (xnew[1] - tree_list[i, 1]) ** 2)
        
        # 如果在重连接范围内，且不是xnew自己
        if distance_to_xnew < 1.6 * t and distance_to_xnew > 0.001:
            # 检查连接是否会碰撞
            if not check_collision(xnew, [tree_list[i, 0], tree_list[i, 1]]):
                # 计算通过新节点的成本
                new_cost = xnew_cost + distance_to_xnew
                
                # 如果新成本更低且不会创建循环，重连接该节点
                if new_cost < tree_list[i, 4] and not would_create_cycle(tree_list, i, xnew_idx): # 只要新节点的某个祖先不是子节点，就不会循环
                    # 更新父节点为新节点
                    tree_list[i, 2] = xnew[0]
                    tree_list[i, 3] = xnew[1]
                    tree_list[i, 4] = new_cost
                    
                    # 使用队列方式更新所有子节点的成本，避免递归
                    update_children_cost_iterative(tree_list, i, new_cost)
    
    return tree_list.tolist()


def would_create_cycle(tree_list, node_idx, new_parent_idx):
    """
    检查重连接是否会创建循环
    
    参数:
        tree_list: 树的节点列表
        node_idx: 要重连接的节点索引
        new_parent_idx: 新父节点索引
    
    返回:
        bool: True表示会创建循环，False表示不会
    """
    # 如果新父节点就是当前节点，显然会创建循环
    if node_idx == new_parent_idx:
        return True
    
    # 检查新父节点是否是当前节点的后代
    current_idx = new_parent_idx
    visited = set() # 被访问过的节点集合，这个集合是给起点准备的，因为起点的父节点是自己，如果不加这个集合，会无限循环
    
    while current_idx != -1 and current_idx not in visited:
        visited.add(current_idx)
        
        # 如果新父节点的某个祖先是当前节点，则会创建循环
        if current_idx == node_idx:
            return True
        
        # 找到当前节点的父节点
        parent_x = tree_list[current_idx, 2]
        parent_y = tree_list[current_idx, 3]
        
        # 寻找父节点的索引
        parent_idx = -1
        for i in range(len(tree_list)):
            if abs(tree_list[i, 0] - parent_x) < 0.001 and abs(tree_list[i, 1] - parent_y) < 0.001:
                parent_idx = i
                break
        
        current_idx = parent_idx
        
        # 如果找不到父节点或已访问过，停止搜索
        if parent_idx == -1 or parent_idx in visited:
            break
    
    return False


def update_children_cost_iterative(tree_list, parent_idx, parent_cost):
    """
    使用迭代方式更新子节点的成本，避免递归深度问题
    
    参数:
        tree_list: 树的节点列表
        parent_idx: 父节点索引
        parent_cost: 父节点的新成本
    """
    # 使用队列来处理需要更新的节点
    queue = [(parent_idx, parent_cost)]
    processed = set()
    
    while queue:
        current_idx, current_cost = queue.pop(0)
        
        # 避免重复处理
        if current_idx in processed:
            continue
        processed.add(current_idx)
        
        current_x = tree_list[current_idx, 0]
        current_y = tree_list[current_idx, 1]
        
        # 找到所有以当前节点为父节点的子节点
        for i in range(len(tree_list)):
            if (abs(tree_list[i, 2] - current_x) < 0.001 and 
                abs(tree_list[i, 3] - current_y) < 0.001 and 
                i != current_idx and i not in processed):
                
                # 计算子节点的新成本
                distance = sqrt((tree_list[i, 0] - current_x) ** 2 + (tree_list[i, 1] - current_y) ** 2)
                new_child_cost = current_cost + distance
                tree_list[i, 4] = new_child_cost
                
                # 将子节点加入队列以更新其子节点
                queue.append((i, new_child_cost))

def find_best_path_cost(tree_list, goal_x, goal_y, threshold=2.0):
    """
    找到到达目标点附近的最优路径成本
    
    参数:
        tree_list: 树的节点列表
        goal_x, goal_y: 目标点坐标
        threshold: 目标点附近的阈值
    
    返回:
        最优路径的成本
    """
    tree_array = np.array(tree_list)
    min_cost = np.inf
    
    for i in range(len(tree_array)):
        distance_to_goal = sqrt((tree_array[i, 0] - goal_x) ** 2 + (tree_array[i, 1] - goal_y) ** 2)
        if distance_to_goal < threshold:
            total_cost = tree_array[i, 4] + distance_to_goal  # 节点成本 + 到目标的距离
            if total_cost < min_cost:
                min_cost = total_cost
    
    return min_cost if min_cost != np.inf else float('inf')

def plot_path_comparison(tree_list, goal_x, goal_y, path_type="first", final_path=None):
    """
    绘制路径对比图（左右布局）
    
    参数:
        tree_list: 当前树的节点列表
        goal_x, goal_y: 目标点坐标
        path_type: "first" 或 "final"
        final_path: 最终路径（当path_type为"final"时使用）
    """
    # 如果是第一次调用，创建全局变量存储第一次路径
    global first_path_data, comparison_fig, comparison_axes, first_tree_array

    if path_type == "first":
        # 创建对比图窗口
        comparison_fig, comparison_axes = plt.subplots(1, 2, figsize=(20, 8))
        
        # 设置左侧子图（第一次路径）
        ax_left = comparison_axes[0]
        ax_left.set_xlim(robot.q_min[0], robot.q_max[0])
        ax_left.set_ylim(robot.q_min[1], robot.q_max[1])
        ax_left.set_xlabel('Joint 1 Angle (rad)', fontsize=12)
        ax_left.set_ylabel('Joint 2 Angle (rad)', fontsize=12)
        ax_left.set_title('First Path Found by RRT*', fontsize=14, fontweight='bold')
        ax_left.grid(True, alpha=0.3)
        
        # 绘制配置空间障碍
        c_env.plot_c_space(ax_left)
        
        # 绘制起点和终点
        ax_left.plot(x0, y0, 'go', markersize=10, label='Start Point')
        ax_left.plot(goal_x, goal_y, marker='*', color='red', markersize=12, label='Goal Point')
        
        # 绘制RRT*树的所有边
        first_tree_array = np.array(tree_list)
        for i in range(len(first_tree_array)):
            node = first_tree_array[i]
            # 跳过起点（父节点是自己）
            if node[0] != node[2] or node[1] != node[3]:
                ax_left.plot([node[0], node[2]], [node[1], node[3]], 'g-', lw=0.8, alpha=0.5)
                ax_left.scatter([node[0]], [node[1]], c='violet', s=2, alpha=0.6)  # 绘制节点
        
        # 找到第一条到达目标的路径
        min_distance = np.inf
        best_node_idx = -1
        goal_threshold = 2.5 * t

        for i in range(len(first_tree_array)):
            distance_to_goal = sqrt((first_tree_array[i, 0] - goal_x) ** 2 + (first_tree_array[i, 1] - goal_y) ** 2)
            if distance_to_goal < goal_threshold and distance_to_goal < min_distance:
                min_distance = distance_to_goal
                best_node_idx = i
        
        first_path_data = None
        if best_node_idx != -1:
            # 回溯路径
            first_path = [[goal_x, goal_y]]
            x = first_tree_array[best_node_idx, 0]
            y = first_tree_array[best_node_idx, 1]
            f_x = first_tree_array[best_node_idx, 2]
            f_y = first_tree_array[best_node_idx, 3]

            first_path.append([x, y])
            
            backtrack_steps = 0
            while [x0, y0] not in first_path and backtrack_steps < len(first_tree_array):
                matching_nodes = first_tree_array[np.where((first_tree_array[:, 0] == f_x) & (first_tree_array[:, 1] == f_y))]
                if len(matching_nodes) == 0:
                    break
                
                search_node = matching_nodes[0]
                first_path.append([search_node[0], search_node[1]])
                f_x = search_node[2]
                f_y = search_node[3]
                backtrack_steps += 1
            
            # 保存第一次路径数据
            first_path_data = np.array(first_path)
            
            # 绘制第一条路径
            ax_left.plot(first_path_data[:, 0], first_path_data[:, 1], 'b-', linewidth=3, 
                    label='First Path', marker='o', markersize=4, 
                    markerfacecolor='blue', markeredgecolor='white', markeredgewidth=1)
            
            # 计算第一条路径的长度
            path_length = 0
            for i in range(len(first_path_data) - 1):
                segment_length = sqrt((first_path_data[i][0] - first_path_data[i+1][0])**2 + 
                                     (first_path_data[i][1] - first_path_data[i+1][1])**2)
                path_length += segment_length
            
            ax_left.text(0.02, 0.02, f'Path Length: {path_length:.2f}\nNodes: {len(first_path_data)}', 
                    transform=ax_left.transAxes, fontsize=10, verticalalignment='bottom',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        ax_left.legend(loc='upper left', fontsize=10)
        
        # 右侧暂时显示提示文本
        ax_right = comparison_axes[1]
        ax_right.text(0.5, 0.5, 'Waiting for final optimized path...', 
                     transform=ax_right.transAxes, fontsize=14, ha='center', va='center')
        ax_right.set_title('Final Optimized Path by RRT*', fontsize=14, fontweight='bold')
        ax_right.set_xticks([])
        ax_right.set_yticks([])
        
        plt.tight_layout()
        # 保存第一次路径图
        # plt.savefig('first_path_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()  # 关闭图形，不显示
        # print("第一次路径图已保存为 'first_path_comparison.png'，等待最终路径完成对比...")
        
    elif path_type == "final" and final_path is not None:
        # 重新创建完整的对比图（包含第一次路径和最终路径）
        comparison_fig, comparison_axes = plt.subplots(1, 2, figsize=(20, 8))
        
        # 设置左侧子图（第一次路径）
        ax_left = comparison_axes[0]
        ax_left.set_xlim(robot.q_min[0], robot.q_max[0])
        ax_left.set_ylim(robot.q_min[1], robot.q_max[1])
        ax_left.set_xlabel('Joint 1 Angle (rad)', fontsize=12)
        ax_left.set_ylabel('Joint 2 Angle (rad)', fontsize=12)
        ax_left.set_title('First Path Found by RRT*', fontsize=14, fontweight='bold')
        ax_left.grid(True, alpha=0.3)
        
        # 绘制左侧配置空间障碍
        c_env.plot_c_space(ax_left)
        
        # 绘制左侧起点和终点
        ax_left.plot(x0, y0, 'go', markersize=10, label='Start Point')
        ax_left.plot(goal_x, goal_y, marker='*', color='red', markersize=12, label='Goal Point')

        # 绘制左侧第一次树的所有节点及其连线
        for i in range(len(first_tree_array)):
          node = first_tree_array[i]
          # 跳过起点（父节点是自己）
          if node[0] != node[2] or node[1] != node[3]:
              ax_left.plot([node[0], node[2]], [node[1], node[3]], 'g-', lw=0.8, alpha=0.5)
              ax_left.scatter([node[0]], [node[1]], c='violet', s=2, alpha=0.6)  # 绘制节点
        
        # 绘制左侧第一次路径（如果存在）
        if first_path_data is not None:
            ax_left.plot(first_path_data[:, 0], first_path_data[:, 1], 'b-', linewidth=3, 
                    label='First Path', marker='o', markersize=4, 
                    markerfacecolor='blue', markeredgecolor='white', markeredgewidth=1)
            
            # 计算第一条路径的长度
            first_path_length = 0
            for i in range(len(first_path_data) - 1):
                segment_length = sqrt((first_path_data[i][0] - first_path_data[i+1][0])**2 + 
                                     (first_path_data[i][1] - first_path_data[i+1][1])**2)
                first_path_length += segment_length
            
            ax_left.text(0.02, 0.02, f'Path Length: {first_path_length:.2f}\nNodes: {len(first_path_data)}', 
                    transform=ax_left.transAxes, fontsize=10, verticalalignment='bottom',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        ax_left.legend(loc='upper left', fontsize=10)
        
        # 设置右侧子图（最终路径）
        ax_right = comparison_axes[1]
        ax_right.clear()
        ax_right.set_xlim(robot.q_min[0], robot.q_max[0])
        ax_right.set_ylim(robot.q_min[1], robot.q_max[1])
        ax_right.set_xlabel('Joint 1 Angle (rad)', fontsize=12)
        ax_right.set_ylabel('Joint 2 Angle (rad)', fontsize=12)
        ax_right.set_title('Final Optimized Path by RRT*', fontsize=14, fontweight='bold')
        ax_right.grid(True, alpha=0.3)
        
        # 绘制配置空间障碍
        c_env.plot_c_space(ax_right)
        
        # 绘制起点和终点
        ax_right.plot(x0, y0, 'go', markersize=10, label='Start Point')
        ax_right.plot(goal_x, goal_y, marker='*', color='red', markersize=12, label='Goal Point')
        
        # 绘制最终树的所有节点及其连线
        tree_array = np.array(tree_list)
        for i in range(len(tree_array)):
            node = tree_array[i]
            if node[0] != node[2] or node[1] != node[3]:
                ax_right.plot([node[0], node[2]], [node[1], node[3]], 'g-', lw=0.8, alpha=0.5)
                ax_right.scatter(node[0], node[1], s=1, c='violet', alpha=0.3)

        # 绘制最终优化路径
        ax_right.plot(final_path[:, 0], final_path[:, 1], 'orange', linewidth=3, 
                label='Final Optimized Path', marker='o', markersize=4, 
                markerfacecolor='orange', markeredgecolor='white', markeredgewidth=1)
        
        # 计算最终路径长度
        final_path_length = 0
        for i in range(len(final_path) - 1):
            segment_length = sqrt((final_path[i][0] - final_path[i+1][0])**2 + 
                                 (final_path[i][1] - final_path[i+1][1])**2)
            final_path_length += segment_length
        
        ax_right.text(0.02, 0.02, f'Path Length: {final_path_length:.2f}\nNodes: {len(final_path)}', 
                transform=ax_right.transAxes, fontsize=10, verticalalignment='bottom',
                bbox=dict(boxstyle='round', facecolor='orange', alpha=0.8))
        
        ax_right.legend(loc='upper left', fontsize=10)
        
        # 计算路径改进
        if first_path_data is not None:
            first_length = 0
            for i in range(len(first_path_data) - 1):
                segment_length = sqrt((first_path_data[i][0] - first_path_data[i+1][0])**2 + 
                                     (first_path_data[i][1] - first_path_data[i+1][1])**2)
                first_length += segment_length
            
            improvement = ((first_length - final_path_length) / first_length) * 100
            comparison_fig.suptitle(f'RRT* Path Optimization Comparison\nImprovement: {improvement:.1f}% shorter', 
                                  fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        # 保存最终对比图
        plt.savefig('./media/final_path_comparison.png', dpi=150, bbox_inches='tight')
        plt.show()  
        print(f"路径对比图已保存为 'final_path_comparison.png'！最终路径长度: {final_path_length:.2f}")

# 全局变量声明
first_path_data = None
comparison_fig = None
comparison_axes = None

# 创建机械臂和碰撞环境实例
robot = Manipulator()           # 创建2D机械臂对象
env = CollisionEnvironment(robot.danger_dist)    # 创建碰撞环境对象

# 创建配置空间实例
c_env = ConfigureEnvironment(robot, env, n1_samples=200, n2_samples=200)  # 创建配置空间实例
c_env.update_c_space()  # 更新配置空间

posibility_choose_goal = 0.3  # 目标偏向采样概率
distance_to_goal_threshold = t * 1.0  # 定义距离目标点的阈值

# ===== 第四部分：RRT*算法主循环 =====
print("\n步骤4：开始RRT*算法主循环...")
start_time = time.time()  # 记录开始时间
# 第一次扩展（算法预热）
print("执行第一次树扩展...")
xrand = product_rand(tree_list, posibility_choose_goal, [xn, yn])  # 生成随机采样点，带目标偏向
xnear = product_near(tree_list, xrand)  # 找到最近节点
xnew = decide_direction(xrand, xnear, t)  # 计算新节点位置

print("检查碰撞并重新采样直到找到无碰撞路径")
collision_count = 0
while check_collision(xnear, xnew):
    collision_count += 1
    if collision_count > 1000:
        print("碰撞次数过多，停止扩展")
        break
    xrand = product_rand(tree_list, posibility_choose_goal, [xn, yn])
    xnear = product_near(tree_list, xrand)
    xnew = decide_direction(xrand, xnear, t)

print("找到无碰撞路径，给xnew找最优父节点")
tree_list, is_get_new_parent = getNewParent(tree_list, t, xnew) # 给xnew找最优父节点，找到则将xnew加入tree_list，否则不加入

if not is_get_new_parent : # 如果没有找到更优父节点，就用xnear作为父节点
    print("没有找到更优父节点，使用xnear作为父节点")
    distance = sqrt((xnew[0] - xnear[0]) ** 2 + (xnew[1] - xnear[1]) ** 2)
    tree_list.append([xnew[0], xnew[1], xnear[0], xnear[1], xnear[4]+distance])
    
print("尝试重连接树中的其他节点以优化路径")
tree_list = random_relink(tree_list, t, xnew)

print(f"第一次扩展完成，避免了{collision_count}次碰撞")

# 主循环：持续迭代优化路径
print("开始RRT*树扩展和路径优化...")
iteration = 1
max_iterations = 1000 * 5  # 恢复正常迭代次数以获得更好的优化
goal_found = False
goal_found_iteration = 0
best_cost = np.inf

# 持续迭代优化
while iteration < max_iterations:
    # 动态调整目标偏向概率：找到路径后增加目标偏向
    # goal_bias = 0.3 if goal_found else 0.1
    goal_bias = posibility_choose_goal
    
    # 生成新的随机采样点
    xrand = product_rand(tree_list, goal_bias, [xn, yn])
    xnear = product_near(tree_list, xrand)
    xnew = decide_direction(xrand, xnear, t)
    
    # 碰撞检测和避免
    collision_attempts = 0
    while check_collision(xnear, xnew) and collision_attempts < 50:
        collision_attempts += 1
        xrand = product_rand(tree_list, goal_bias, [xn, yn])
        xnear = product_near(tree_list, xrand)
        xnew = decide_direction(xrand, xnear, t)
    
    # 如果经过多次尝试仍有碰撞，跳过这次迭代
    if collision_attempts >= 50:
        print(f"迭代 {iteration} 多次碰撞，跳过此次扩展")
        iteration += 1
        continue
    
    # 使用RRT*的重写和重连接机制添加新节点
    tree_list,is_get_new_parent = getNewParent(tree_list, t, xnew)
    if not is_get_new_parent : # 如果没有找到更优父节点，就用xnear作为父节点
        distance = sqrt((xnew[0] - xnear[0]) ** 2 + (xnew[1] - xnear[1]) ** 2)
        tree_list.append([xnew[0], xnew[1], xnear[0], xnear[1], xnear[4]+distance])
    tree_list = random_relink(tree_list, t, xnew)
    
    # 检查是否首次接近目标
    distance_to_goal = sqrt((xnew[0] - xn) ** 2 + (xnew[1] - yn) ** 2)
    if not goal_found and distance_to_goal <= distance_to_goal_threshold:
        goal_found = True
        goal_found_iteration = iteration
        print(f"🎯 在第{iteration}次迭代找到目标附近的路径！开始路径优化...")
        flag_time = time.time()
        
        # 绘制第一次找到的路径
        print("绘制第一次找到的路径图...")
        plot_path_comparison(tree_list, xn, yn, "first")
        print("第一次路径图已生成！")
    
    # 跟踪最佳成本
    if goal_found:
        # 找到当前最优路径成本
        current_best_cost = find_best_path_cost(tree_list, xn, yn)
        if current_best_cost < best_cost:
            best_cost = current_best_cost
            print(f"✅ 第{iteration}次迭代：路径成本优化为 {best_cost:.2f}")

    iteration += 1
    
    # 每100次迭代打印进度
    if iteration % 100 == 0:
        current_distance_to_goal = sqrt((xnew[0] - xn) ** 2 + (xnew[1] - yn) ** 2)
        if goal_found:
            print(f"📊 迭代次数: {iteration}, 最佳路径成本: {best_cost:.2f}, 当前距离目标: {current_distance_to_goal:.2f}")
        else:
            print(f"🔍 迭代次数: {iteration}, 当前距离目标: {current_distance_to_goal:.2f}, 树节点数: {len(tree_list)}")

end_time = time.time()  # 记录结束时间
print(f"🏁 RRT*树扩展完成！总迭代次数: {iteration}")
if goal_found:
    print(f"📈 路径优化迭代次数: {iteration - goal_found_iteration}")
    print(f"🎯 最终最优路径成本: {best_cost:.2f}")
else:
    print("⚠️ 未找到到达目标的路径")
print(f"最终节点坐标: ({xnew[0]:.2f}, {xnew[1]:.2f})")
print(f"距离目标点: {sqrt((xnew[0] - xn) ** 2 + (xnew[1] - yn) ** 2):.2f}")

# 将树转换为numpy数组便于处理
tree_list = np.array(tree_list)

# 寻找距离目标点最近且成本最低的节点
min_cost = np.inf
best_node_idx = -1
goal_threshold = 2.5 * t  # 目标点附近的阈值

# 如果仍然没找到，选择最近的节点
if best_node_idx == -1:
    min_distance = np.inf
    print("未找到合适节点，选择距离最近的节点...")
    for i in range(len(tree_list)):
        distance_to_goal = sqrt((tree_list[i, 0] - xn) ** 2 + (tree_list[i, 1] - yn) ** 2)
        if distance_to_goal < min_distance:
            min_distance = distance_to_goal
            best_node_idx = i
    min_cost = tree_list[best_node_idx, 4] + min_distance

print(f"✅ 选择节点索引 {best_node_idx}")
print(f"📊 节点坐标: ({tree_list[best_node_idx, 0]:.2f}, {tree_list[best_node_idx, 1]:.2f})")
print(f"📏 距离目标点: {sqrt((tree_list[best_node_idx, 0] - xn) ** 2 + (tree_list[best_node_idx, 1] - yn) ** 2):.2f}")
print(f"💰 路径总成本: {min_cost:.2f}")

# 初始化路径列表，从目标点开始
routine_list = [[xn, yn]]  # 路径列表，包含目标点

# 获取最佳节点的信息
x = tree_list[best_node_idx, 0]         # 最佳节点的x坐标
y = tree_list[best_node_idx, 1]         # 最佳节点的y坐标
f_x = tree_list[best_node_idx, 2]       # 最佳节点的父节点x坐标
f_y = tree_list[best_node_idx, 3]       # 最佳节点的父节点y坐标

# 将最佳节点添加到路径中
routine_list.append([x, y])

# 从最后一个节点开始，沿着父节点链回溯到起点
search_list = []
backtrack_steps = 0

print("开始路径回溯...")
while [x0, y0] not in routine_list:
    # 在树中找到坐标为(f_x, f_y)的节点
    matching_nodes = tree_list[np.where((tree_list[:, 0] == f_x) & (tree_list[:, 1] == f_y))]
    
    if len(matching_nodes) == 0:
        print("警告：路径回溯中断，未找到父节点")
        break
    
    # 获取找到的节点信息
    search_list = matching_nodes[0].tolist()
    
    # 将该节点添加到路径中
    routine_list.append([search_list[0], search_list[1]])
    
    # 更新父节点坐标，继续向上回溯
    f_x = search_list[2]
    f_y = search_list[3]
    
    backtrack_steps += 1
    
    # 防止无限循环
    if backtrack_steps > len(tree_list):
        print("警告：回溯步数超过树节点数，可能存在环路")
        break

print(f"路径回溯完成，共{backtrack_steps}步")
print(f"最终路径包含{len(routine_list)}个节点")

# 显示完整路径坐标（只显示前10个节点，避免输出过长）
print("\n完整路径坐标（从目标到起点，显示前10个节点）：")
for i, point in enumerate(routine_list[:10]):
    print(f"  节点{i+1}: ({point[0]:.2f}, {point[1]:.2f})")
if len(routine_list) > 10:
    print(f"  ... 还有{len(routine_list)-10}个节点")

# 将路径转换为numpy数组
routine_list = np.array(routine_list)

# 调用对比绘制函数显示最终路径
if goal_found:
    print("绘制最终路径对比图...")
    plot_path_comparison(tree_list, xn, yn, "final", routine_list)
else:
    print("未找到有效路径，创建单独的最终结果图...")
    # 创建一个简单的最终结果图
    plt.figure(figsize=(12, 10))
    plt.xlim(robot.q_min[0], robot.q_max[0])
    plt.ylim(robot.q_min[1], robot.q_max[1])
    plt.xlabel('Joint 1 Angle (rad)', fontsize=14)
    plt.ylabel('Joint 2 Angle (rad)', fontsize=14)
    plt.title('RRT* Final Result (No Path Found)', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # 绘制配置空间障碍
    c_env.plot_c_space(plt.gca())
    
    # 绘制起点和终点
    plt.plot(x0, y0, 'go', markersize=12, label='Start Point')
    plt.plot(xn, yn, marker='*', color='red', markersize=15, label='Goal Point')
    
    # 绘制最终树
    tree_array = np.array(tree_list)
    for i in range(len(tree_array)):
        node = tree_array[i]
        if node[0] != node[2] or node[1] != node[3]:
            plt.plot([node[0], node[2]], [node[1], node[3]], 'g-', lw=1, alpha=0.6)
    
    plt.plot(tree_array[:, 0], tree_array[:, 1], 'violet', marker='o', markersize=3, alpha=0.7, label='Tree Nodes')
    plt.legend()
    plt.tight_layout()
    # 保存单独结果图
    plt.savefig('no_path_found_result.png', dpi=150, bbox_inches='tight')
    plt.close()  # 关闭图形，不显示
    print("结果图已保存为 'no_path_found_result.png'")

# 计算路径统计信息
path_length = 0
for i in range(len(routine_list) - 1):
    segment_length = sqrt((routine_list[i][0] - routine_list[i+1][0])**2 + 
                         (routine_list[i][1] - routine_list[i+1][1])**2)
    path_length += segment_length

print(f"\n=== RRT*路径规划结果统计 ===")
print(f"🎯 路径总长度: {path_length:.2f} 单位")
print(f"📍 路径节点数: {len(routine_list)}")
print(f"🌳 RRT*树节点数: {len(tree_list)}")
print(f"🔄 算法迭代次数: {iteration}")
print(f"📏 平均每次迭代扩展距离: {t} 单位")
if goal_found:
    print(f"⏱️ 首次找到路径的迭代: {goal_found_iteration}")
    print(f"⏳ 找到有效路径用时: {flag_time - start_time:.2f} 秒")
    print(f"🔧 路径优化迭代次数: {iteration - goal_found_iteration}")
    print(f"💎 最终路径成本: {best_cost:.2f}")
    print(f"⏳ 路径优化用时: {end_time - flag_time:.2f} 秒")
print(f"🎯 算法收敛性: {'已收敛到最优解' if goal_found else '未完全收敛'}")
print(f"⏳ 总运行时间: {end_time - start_time:.2f} 秒")
# 显示图形
# 自动调整
# plt.tight_layout()
plt.show()

"""创建笛卡尔空间动画的函数"""
def create_animation():
  import matplotlib.animation as animation

  q_log = np.array(routine_list)  # 获取关节轨迹
  # 翻转q_log，使其从起点到终点
  q_log = q_log[::-1]
  qd = np.array([xn, yn])  # 目标位置

  fig, ax = plt.subplots(dpi=100)
  ax.set_xticks([])
  ax.set_yticks([])
  ax.set_xlim(-1, 1.5)
  ax.set_ylim(-0.5, 1.5)

  # 绘制障碍物环境
  plotEnvironment(ax, env)
  
  # 绘制起始和目标配置
  # 末端执行器位置
  end_pos = robot.fk(qd)[-1]
  ax.plot(end_pos[0], end_pos[1], 'r*', markersize=12, label='goal')  # 目标位置
  
  # 计算所有末端执行器位置用于轨迹显示
  X_all = np.empty((len(q_log), 3, 2))
  for k in range(len(q_log)):
    X_all[k] = robot.fk(q_log[k])
  
  # 初始化动画元素
  robot_line, = ax.plot([], [], 'k-', linewidth=2)
  robot_joints, = ax.plot([], [], 'mo', markersize=6)
  end_effector_trail, = ax.plot([], [], 'm-', alpha=0.7, linewidth=1, label='end-effector trail')
  
  ax.legend()
  ax.set_title('2D Manipulator RRT* Trajectory Animation')
  
  # 记录初始的patches数量（障碍物等固定元素）
  initial_patches_count = len(ax.patches)
  
  def animate(frame):
    # 当前机械臂配置
    positions = X_all[frame]
    
    # 更新机械臂链接线
    robot_line.set_data(positions[:,0], positions[:,1])
    
    # 更新关节点
    robot_joints.set_data(positions[1:,0], positions[1:,1])

    # 清除之前动态添加的危险区域patches（保留固定的环境障碍物）
    # 只保留初始的patches（障碍物等固定元素）
    while len(ax.patches) > initial_patches_count:
        ax.patches[-1].remove()
    
    # 绘制机械臂危险区域
    for i in range(positions.shape[0]-1):
        p1 = positions[i]
        p2 = positions[i+1]
        
        # 为每个关节添加危险区域圆圈
        joint1_circle = patches.Circle(p1, robot.danger_dist, color='red', alpha=0.3)
        joint2_circle = patches.Circle(p2, robot.danger_dist, color='red', alpha=0.3)
        ax.add_patch(joint1_circle)
        ax.add_patch(joint2_circle)
        
        # 计算线段方向向量
        e12 = p2 - p1
        # 计算法向量（垂直于线段），和e12点乘为0
        n = np.array([-e12[1], e12[0]])  
        if np.linalg.norm(n) > 0:  # 避免除零错误
            n = n / np.linalg.norm(n) * robot.danger_dist  # 归一化并缩放到安全距离大小
            # 计算线段两侧的平行线端点
            p1_left = p1 + n
            p1_right = p1 - n
            p2_left = p2 + n
            p2_right = p2 - n
            # 画出危险区域（用多边形填充）
            polygon = patches.Polygon([p1_left, p2_left, p2_right, p1_right], 
                                    color='red', alpha=0.3)
            ax.add_patch(polygon)
    
    # 更新末端执行器轨迹
    if frame > 0:
      trail_x = X_all[:frame+1, -1, 0]
      trail_y = X_all[:frame+1, -1, 1]
      end_effector_trail.set_data(trail_x, trail_y)
    
    return robot_line, robot_joints, end_effector_trail
  
  # 创建动画
  anim = animation.FuncAnimation(fig, animate, frames=len(q_log), 
                  interval=100, blit=False, repeat=True)

  # 尝试保存为不同格式 - 优先保存mp4
  save_path = './media/'  # 保存路径
  import os
  if not os.path.exists(save_path):
      os.makedirs(save_path)
  os.chdir(save_path)  # 切换到保存路径
  try:
    # 首先尝试保存为mp4格式
    anim.save('rrt_star_trajectory.mp4', writer='ffmpeg', fps=10, bitrate=1800)
    print("Animation saved as 'rrt_star_trajectory.mp4'")
  except Exception as e:
    print(f"Could not save mp4 file: {e}")
    try:
        # 如果mp4失败，尝试gif
        anim.save('rrt_star_trajectory.gif', writer='pillow', fps=10)
        print("Animation saved as 'rrt_star_trajectory.gif'")
    except Exception as e:
        print(f"Could not save gif file: {e}")
        print("Animation created but not saved. You can view it in the notebook.")
  
  plt.tight_layout()
  return anim

# 调用函数创建动画
animation = create_animation()  # 创建并保存动画

# 再次忽略警告（代码结尾清理）
warnings.filterwarnings('ignore')
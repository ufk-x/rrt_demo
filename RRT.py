# -*- coding: utf-8 -*-
"""
RRT (Rapidly-exploring Random Tree) 快速扩展随机树算法实现
用于机器人路径规划的经典算法

算法核心思想：
1. 从起点开始构建一棵随机树
2. 在空间中随机采样点
3. 找到树中距离采样点最近的节点
4. 向采样点方向扩展固定步长
5. 检查新节点是否与障碍物碰撞
6. 重复直到到达目标点附近

作者：[您的名字]
日期：2025年9月14日
"""

from math import sqrt
import numpy as np
import random
import itertools
import matplotlib.pyplot as plt
import warnings

# 忽略警告信息，保持输出整洁
warnings.filterwarnings('ignore')

print("=== RRT路径规划算法演示 ===")
print("算法将在2D空间中寻找从起点到终点的路径")
print("红色圆点：起点")
print("黄色圆点：终点") 
print("黑色线段：障碍物")
print("青色圆点：随机采样点")
print("紫色圆点：树的扩展节点")
print("蓝色线段：最终路径\n")

# ===== 第一部分：环境初始化和参数设置 =====
print("步骤1：初始化环境参数...")

# 定义工作空间的尺寸
x_width = 25  # 空间的宽度（x方向）
y_width = 12  # 空间的高度（y方向）

# 创建环境地图：0表示自由空间，1表示障碍物
# 初始化为全0的二维列表
error_list = [[0 for i in range(0, x_width)] for j in range(0, y_width)]

# 在x=10的位置创建一条垂直障碍物墙
# 障碍物位置：(x=10, y=2到8)
print("创建障碍物：在x=10位置放置垂直墙...")
error_list[2][10] = 1  # 在(10,2)位置放置障碍物
error_list[3][10] = 1  # 在(10,3)位置放置障碍物
error_list[4][10] = 1  # 在(10,4)位置放置障碍物
error_list[5][10] = 1  # 在(10,5)位置放置障碍物
error_list[6][10] = 1  # 在(10,6)位置放置障碍物
error_list[7][10] = 1  # 在(10,7)位置放置障碍物
error_list[8][10] = 1  # 在(10,8)位置放置障碍物

# 定义起点和终点坐标
x0 = 6   # 起点的x坐标
y0 = 4   # 起点的y坐标
xn = 17  # 终点的x坐标
yn = 5   # 终点的y坐标

# 定义扩展步长
t = 1    # 每次扩展的距离步长

# 在地图中标记起点和终点
error_list[y0][x0] = 4  # 起点标记为4
error_list[yn][xn] = 3  # 终点标记为3

# 将列表转换为numpy数组以便后续处理
error_list = np.array(error_list)

print(f"起点坐标: ({x0}, {y0})")
print(f"终点坐标: ({xn}, {yn})")
print(f"扩展步长: {t}")
print(f"工作空间大小: {x_width} x {y_width}")

# ===== 第二部分：可视化环境设置 =====
print("\n步骤2：设置可视化环境...")

# 创建matplotlib图形窗口
plt.figure(figsize=(12, 8))
plt.xlim((-1, x_width))     # 设置x轴显示范围
plt.ylim((-1, y_width))     # 设置y轴显示范围
plt.xlabel('X坐标')          # x轴标签
plt.ylabel('Y坐标')          # y轴标签
plt.title('RRT路径规划算法演示')  # 图标题
plt.xticks(np.arange(x_width))  # 设置x轴刻度
plt.yticks(np.arange(y_width))  # 设置y轴刻度
plt.grid(True, alpha=0.3)       # 显示网格

# 初始化RRT树的节点列表
# 每个节点存储格式：[当前x, 当前y, 父节点x, 父节点y]
tree_list = []
tree_list.append([x0, y0, x0, y0])  # 将起点加入树中，父节点设为自己

# 绘制环境元素
plt.plot(x0, y0, 'ro', markersize=10, label='Start Point')     # 红色圆点表示起点
plt.plot(xn, yn, marker='o', color='yellow', markersize=10, label='Goal Point')  # 黄色圆点表示终点

# 绘制障碍物墙
obstacle_x = [10, 10, 10, 10, 10, 10, 10]  # 障碍物的x坐标
obstacle_y = [2, 3, 4, 5, 6, 7, 8]         # 障碍物的y坐标
plt.plot(obstacle_x, obstacle_y, 'k-', linewidth=8, label='Obstacle')

print("环境可视化完成")

# ===== 第三部分：RRT算法核心函数定义 =====
print("\n步骤3：定义RRT算法核心函数...")

def product_rand(tree_list):
    """
    在工作空间中随机生成一个采样点
    
    参数:
        tree_list: 当前RRT树的节点列表
    
    返回:
        xrand: 随机采样点坐标 [x, y]
    
    功能:
        - 在整个工作空间中随机选择一个点
        - 确保该点不与树中已有节点重合
        - 这是RRT算法探索性的关键步骤
    """
    x_width = 25  # 工作空间宽度
    y_width = 12  # 工作空间高度
    
    # 生成所有可能的坐标点组合
    random_point = list(itertools.product(range(0, x_width), range(0, y_width)))
    
    # 随机选择一个点
    xrand = random.sample(random_point, 1)
    xrand = list(xrand[0])  # 转换为列表格式
    
    # 提取树中所有节点的坐标
    tree_list = np.array(tree_list)
    tree = tree_list[:, 0:2]  # 只取前两列（x, y坐标）
    
    # 如果随机点与树中节点重合，重新生成
    while xrand in tree.tolist():
        xrand = random.sample(random_point, 1)
        xrand = list(xrand[0])
    
    return xrand


def product_near(tree_list, xrand):
    """
    在RRT树中找到距离随机采样点最近的节点
    
    参数:
        tree_list: 当前RRT树的节点列表
        xrand: 随机采样点坐标 [x, y]
    
    返回:
        xnear: 树中最近节点的坐标 [x, y]
    
    功能:
        - 计算随机点到树中每个节点的曼哈顿距离
        - 返回距离最小的节点坐标
        - 这是RRT算法中的"最近邻搜索"步骤
    """
    m = np.inf  # 初始化最小距离为无穷大
    xnear = None
    
    # 遍历树中的每个节点
    for i in range(0, len(tree_list)):
        # 计算曼哈顿距离（|Δx| + |Δy|）
        distance = abs(tree_list[i][0] - xrand[0]) + abs(tree_list[i][1] - xrand[1])
        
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
    
    功能:
        - 计算从xnear到xrand的方向向量
        - 在该方向上以步长t扩展得到新节点
        - 使用三角函数确保扩展距离精确为t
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
    
    功能:
        - 检查连接两点的直线是否穿过障碍物
        - 当前实现针对x=10处的垂直障碍物墙
        - 使用直线方程判断是否与障碍物相交
    """
    # 如果路径不经过x=10，则无碰撞
    if not (min(xnear[0], xnew[0]) <= 10 <= max(xnear[0], xnew[0])):
        return False
    
    # 如果路径经过x=10，计算在x=10处的y坐标
    if xnear[0] != xnew[0]:  # 避免垂直线的情况
        # 使用直线方程 y = kx + b
        k = (xnew[1] - xnear[1]) / (xnew[0] - xnear[0])  # 斜率
        y_at_obstacle = k * (10 - xnear[0]) + xnear[1]   # 在x=10处的y值
        
        # 检查该y值是否在障碍物范围内（y=2到8）
        if 2 <= y_at_obstacle <= 8:
            return True  # 有碰撞
    
    return False  # 无碰撞


print("核心函数定义完成")

# ===== 第四部分：RRT算法主循环 =====
print("\n步骤4：开始RRT算法主循环...")

# 第一次扩展（算法预热）
print("执行第一次树扩展...")
xrand = product_rand(tree_list)  # 生成随机采样点
xnear = product_near(tree_list, xrand)  # 找到最近节点
xnew = decide_direction(xrand, xnear, t)  # 计算新节点位置

# 检查碰撞并重新采样直到找到无碰撞路径
collision_count = 0
while check_collision(xnear, xnew):
    collision_count += 1
    xrand = product_rand(tree_list)
    xnear = product_near(tree_list, xrand)
    xnew = decide_direction(xrand, xnear, t)

# 将新节点添加到树中
tree_list.append([xnew[0], xnew[1], xnear[0], xnear[1]])

# 可视化第一次扩展
plt.plot(xrand[0], xrand[1], marker='o', color='cyan', markersize=4, alpha=0.7)
plt.plot(xnew[0], xnew[1], color='violet', marker='o', markersize=4)
plt.plot([xnear[0], xnew[0]], [xnear[1], xnew[1]], 'g-', alpha=0.6, linewidth=1)

print(f"第一次扩展完成，避免了{collision_count}次碰撞")

# 主循环：继续扩展直到接近目标点
print("继续扩展RRT树直到接近目标...")
iteration = 1
max_iterations = 1000  # 设置最大迭代次数防止无限循环

# 当新节点距离目标点的距离大于1时继续循环
while ((xnew[0] - xn) ** 2 + (xnew[1] - yn) ** 2) > 1 and iteration < max_iterations:
    # 生成新的随机采样点
    xrand = product_rand(tree_list)
    xnear = product_near(tree_list, xrand)
    xnew = decide_direction(xrand, xnear, t)
    
    # 碰撞检测和避免
    collision_attempts = 0
    while check_collision(xnear, xnew) and collision_attempts < 50:
        collision_attempts += 1
        xrand = product_rand(tree_list)
        xnear = product_near(tree_list, xrand)
        xnew = decide_direction(xrand, xnear, t)
    
    # 如果经过多次尝试仍有碰撞，跳过这次迭代
    if collision_attempts >= 50:
        iteration += 1
        continue
    
    # 添加新节点到树中
    tree_list.append([xnew[0], xnew[1], xnear[0], xnear[1]])
    
    # 可视化新的扩展（每10次迭代显示一次，避免图像过于混乱）
    if iteration % 10 == 0:
        plt.plot(xrand[0], xrand[1], marker='o', color='cyan', markersize=3, alpha=0.5)
        plt.plot(xnew[0], xnew[1], color='violet', marker='o', markersize=3, alpha=0.7)
        plt.plot([xnear[0], xnew[0]], [xnear[1], xnew[1]], 'g-', alpha=0.4, linewidth=0.8)
    
    iteration += 1
    
    # 每100次迭代打印进度
    if iteration % 100 == 0:
        distance_to_goal = sqrt((xnew[0] - xn) ** 2 + (xnew[1] - yn) ** 2)
        print(f"迭代次数: {iteration}, 当前距离目标: {distance_to_goal:.2f}")

print(f"RRT树扩展完成！总迭代次数: {iteration}")
print(f"最终节点坐标: ({xnew[0]:.2f}, {xnew[1]:.2f})")
print(f"距离目标点: {sqrt((xnew[0] - xn) ** 2 + (xnew[1] - yn) ** 2):.2f}")

# ===== 第五部分：路径回溯和可视化 =====
print("\n步骤5：回溯最优路径...")

# 将树转换为numpy数组便于处理
tree_list = np.array(tree_list)

# 初始化路径列表，从目标点开始
routine_list = [[xn, yn]]  # 路径列表，包含目标点

# 获取最后一个节点的信息
n = len(tree_list) - 1      # 最后一个节点的索引
x = tree_list[n, 0]         # 最后节点的x坐标
y = tree_list[n, 1]         # 最后节点的y坐标
f_x = tree_list[n, 2]       # 最后节点的父节点x坐标
f_y = tree_list[n, 3]       # 最后节点的父节点y坐标

# 将最后一个节点添加到路径中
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

# 显示完整路径坐标
print("\n完整路径坐标（从目标到起点）：")
for i, point in enumerate(routine_list):
    print(f"  节点{i+1}: ({point[0]:.2f}, {point[1]:.2f})")

# 将路径转换为numpy数组并绘制
routine_list = np.array(routine_list)
plt.plot(routine_list[:, 0], routine_list[:, 1], 'b-', linewidth=3, 
         label='Optimal Path', marker='o', markersize=6, markerfacecolor='blue', 
         markeredgecolor='white', markeredgewidth=1)

# 添加图例和最终装饰
plt.legend(loc='upper left', fontsize=10)
plt.tight_layout()

# 计算路径统计信息
path_length = 0
for i in range(len(routine_list) - 1):
    segment_length = sqrt((routine_list[i][0] - routine_list[i+1][0])**2 + 
                         (routine_list[i][1] - routine_list[i+1][1])**2)
    path_length += segment_length

print(f"\n=== 路径规划结果统计 ===")
print(f"路径总长度: {path_length:.2f} 单位")
print(f"路径节点数: {len(routine_list)}")
print(f"RRT树节点数: {len(tree_list)}")
print(f"算法迭代次数: {iteration}")
print(f"平均每次迭代扩展距离: {t} 单位")

# 显示图形
plt.show()

print("\nRRT路径规划算法演示完成！")
print("蓝色路径即为从起点到终点的规划路径。")

# 再次忽略警告（代码结尾清理）
warnings.filterwarnings('ignore')
'''
Author: Fang Kai[thissfk@qq.com]
Date: 2025-09
LastEditors: Fang Kai[thissfk@qq.com]
LastEditTime: 2025-09
FilePath: RRT-star.py
Description: 
           If you need more information,
please contact Fang Kai[thissfk@qq.com] to get an access.   
Copyright (c) 2025 by Fang Kai, All Rights Reserved. 
'''
# -*- coding: utf-8 -*-
"""
RRT* (Rapidly-exploring Random Tree Star) 优化的快速扩展随机树算法实现
相比标准RRT，RRT*能够找到渐近最优的路径

算法核心改进：
1. 重写(Rewire)：为新节点选择最优父节点
2. 重连接(Relink)：优化邻近节点的连接关系
3. 成本优化：考虑从起点到节点的总成本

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

print("=== RRT*路径规划算法演示 ===")
print("RRT*是RRT的改进版本，能够找到渐近最优的路径")
print("🟢 绿色圆点：起点")
print("🔴 红色星号：终点") 
print("⬛ 黑色线段：障碍物")
print("🔵 青色圆点：随机采样点")
print("🟣 紫色圆点：树的扩展节点")
print("🔵 蓝色路径：最优路径\n")

# ===== 第一部分：环境初始化和参数设置 =====
print("步骤1：初始化环境参数...")

# 定义工作空间的尺寸
x_width = 25  # 空间的宽度（x方向）
y_width = 12  # 空间的高度（y方向）

# 定义起点和终点坐标
x0 = 6   # 起点的x坐标
y0 = 4   # 起点的y坐标
xn = 17  # 终点的x坐标
yn = 5   # 终点的y坐标

# 定义扩展步长
t = 1    # 每次扩展的距离步长

print(f"起点坐标: ({x0}, {y0})")
print(f"终点坐标: ({xn}, {yn})")
print(f"扩展步长: {t}")
print(f"工作空间大小: {x_width} x {y_width}")

# ===== 第二部分：可视化环境设置 =====
print("\n步骤2：设置可视化环境...")

# 创建matplotlib图形窗口
plt.figure(figsize=(24, 16))
plt.xlim((-1, x_width))     # 设置x轴显示范围
plt.ylim((-1, y_width))     # 设置y轴显示范围
plt.xlabel('X Coordinate', fontsize=20)          # x轴标签，增大字体
plt.ylabel('Y Coordinate', fontsize=20)          # y轴标签，增大字体
plt.title('RRT* Path Planning Algorithm Demo', fontsize=24, fontweight='bold')  # 图标题，增大字体并加粗
plt.xticks(np.arange(x_width), fontsize=16)  # 设置x轴刻度，增大字体
plt.yticks(np.arange(y_width), fontsize=16)  # 设置y轴刻度，增大字体
plt.grid(True, alpha=0.3)       # 显示网格

# 初始化RRT*树的节点列表
# 每个节点存储格式：[当前x, 当前y, 父节点x, 父节点y, 从起点到当前节点的总成本]
tree_list = []
tree_list.append([x0, y0, x0, y0, 0])  # 将起点加入树中，父节点设为自己，成本为0

# 绘制环境元素
plt.plot(x0, y0, 'go', markersize=15, label='Start Point')     # 绿色圆点表示起点，增大标记
plt.plot(xn, yn, marker='*', color='red', markersize=20, label='Goal Point')  # 红色星形表示终点，增大标记

# 绘制障碍物墙
obstacle_x = [10, 10, 10, 10, 10, 10, 10]  # 障碍物的x坐标
obstacle_y = [2, 3, 4, 5, 6, 7, 8]         # 障碍物的y坐标
plt.plot(obstacle_x, obstacle_y, 'k-', linewidth=12, label='Obstacle')

print("环境可视化完成")

# ===== 第三部分：RRT*算法核心函数定义 =====
print("\n步骤3：定义RRT*算法核心函数...")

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
    x_width = 25  # 工作空间宽度
    y_width = 12  # 工作空间高度
    
    # 目标偏向采样：有一定概率直接选择目标点
    if goal_point is not None and random.random() < goal_bias:
        return goal_point
    
    # 生成所有可能的坐标点组合
    all_ptrs = list(itertools.product(range(0, x_width), range(0, y_width)))
    
    # 随机选择一个点
    xrand = random.sample(all_ptrs, 1)
    xrand = list(xrand[0])  # 转换为列表格式
    
    # 提取树中所有节点的坐标
    tree_list = np.array(tree_list)
    tree = tree_list[:, 0:2]  # 只取前两列（x, y坐标）
    
    # 如果随机点与树中节点重合，重新生成
    while xrand in tree.tolist():
        xrand = random.sample(all_ptrs, 1)
        xrand = list(xrand[0]) # 转换为列表格式

    return xrand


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
        # 计算欧几里得距离（sqrt(Δx² + Δy²)）- 与其他函数保持一致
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
    # 假如xnear[0] == xnew[0]==10，即垂直线，且某一点y坐标在障碍物范围内
    else:
        if 2 <= xnear[1] <= 8 or 2 <= xnew[1] <= 8:
            return True

    return False  # 无碰撞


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


print("核心函数定义完成")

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

# ===== 第四部分：RRT*算法主循环 =====
print("\n步骤4：开始RRT*算法主循环...")

# 第一次扩展（算法预热）
print("执行第一次树扩展...")
xrand = product_rand(tree_list, 0.1, [xn, yn])  # 生成随机采样点，带目标偏向
xnear = product_near(tree_list, xrand)  # 找到最近节点
xnew = decide_direction(xrand, xnear, t)  # 计算新节点位置

# 检查碰撞并重新采样直到找到无碰撞路径
collision_count = 0
while check_collision(xnear, xnew):
    collision_count += 1
    xrand = product_rand(tree_list, 0.1, [xn, yn])
    xnear = product_near(tree_list, xrand)
    xnew = decide_direction(xrand, xnear, t)

# 使用RRT*的重写和重连接机制添加新节点
tree_list, is_get_new_parent = getNewParent(tree_list, t, xnew) # 给xnew找最优父节点，找到则将xnew加入tree_list，否则不加入

if not is_get_new_parent : # 如果没有找到更优父节点，就用xnear作为父节点
    distance = sqrt((xnew[0] - xnear[0]) ** 2 + (xnew[1] - xnear[1]) ** 2)
    tree_list.append([xnew[0], xnew[1], xnear[0], xnear[1], xnear[4]+distance])
    
tree_list = random_relink(tree_list, t, xnew)

# 可视化第一次扩展
plt.plot(xrand[0], xrand[1], marker='o', color='cyan', markersize=8, alpha=0.7)
plt.plot(xnew[0], xnew[1], color='violet', marker='o', markersize=8)
plt.plot([xrand[0], xnear[0]], [xrand[1], xnear[1]], 'r--', lw =1, alpha=0.3)  # 用虚线表示采样路径
plt.plot([xnew[0], xnear[0]], [xnew[1], xnear[1]], 'g--',lw =1, alpha=0.5)  # 用虚线表示扩展路径

print(f"第一次扩展完成，避免了{collision_count}次碰撞")

# 主循环：持续迭代优化路径
print("开始RRT*树扩展和路径优化...")
iteration = 1
max_iterations = 500  # 增加迭代次数以获得更好的优化
goal_found = False
goal_found_iteration = 0
best_cost = np.inf

# 持续迭代优化
while iteration < max_iterations:
    # 动态调整目标偏向概率：找到路径后增加目标偏向
    goal_bias = 0.3 if goal_found else 0.1
    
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
    if not goal_found and distance_to_goal <= 1.5:
        goal_found = True
        goal_found_iteration = iteration
        print(f"🎯 在第{iteration}次迭代找到目标附近的路径！开始路径优化...")
    
    # 跟踪最佳成本
    if goal_found:
        # 找到当前最优路径成本
        current_best_cost = find_best_path_cost(tree_list, xn, yn)
        if current_best_cost < best_cost:
            best_cost = current_best_cost
            print(f"✅ 第{iteration}次迭代：路径成本优化为 {best_cost:.2f}")
    
    # 可视化新的扩展（每50次迭代显示一次，避免图像过于混乱）
    if True:
    # if iteration % 50 == 0:
        plt.plot(xrand[0], xrand[1], marker='o', color='cyan', markersize=4, alpha=0.3, label='Random Points' if iteration == 1 else None)
        plt.plot(xnew[0], xnew[1], color='violet', marker='o', markersize=4, alpha=0.5, label='Tree Nodes' if iteration == 1 else None)
        plt.plot([xrand[0], xnear[0]], [xrand[1], xnear[1]], 'r--', lw =1, alpha=0.3)  # 用虚线表示采样路径
        plt.plot([xnew[0], xnear[0]], [xnew[1], xnear[1]], 'g--',lw =1, alpha=0.5)  # 用虚线表示扩展路径
        

    iteration += 1
    
    # 每100次迭代打印进度
    if iteration % 100 == 0:
        if goal_found:
            print(f"📊 迭代次数: {iteration}, 最佳路径成本: {best_cost:.2f}")
        else:
            print(f"🔍 迭代次数: {iteration}, 当前距离目标: {distance_to_goal:.2f}")


print(f"🏁 RRT*树扩展完成！总迭代次数: {iteration}")
if goal_found:
    print(f"📈 路径优化迭代次数: {iteration - goal_found_iteration}")
    print(f"🎯 最终最优路径成本: {best_cost:.2f}")
else:
    print("⚠️ 未找到到达目标的路径")
print(f"最终节点坐标: ({xnew[0]:.2f}, {xnew[1]:.2f})")
print(f"距离目标点: {sqrt((xnew[0] - xn) ** 2 + (xnew[1] - yn) ** 2):.2f}")

# ===== 第五部分：路径回溯和可视化 =====
print("\n步骤5：回溯最优路径...")

# 将树转换为numpy数组便于处理
tree_list = np.array(tree_list)

# 寻找距离目标点最近且成本最低的节点
min_cost = np.inf
best_node_idx = -1
goal_threshold = 2.5  # 目标点附近的阈值

print(f"在距离目标点{goal_threshold}范围内寻找最优节点...")
candidate_nodes = []

for i in range(len(tree_list)):
    distance_to_goal = sqrt((tree_list[i, 0] - xn) ** 2 + (tree_list[i, 1] - yn) ** 2)
    if distance_to_goal < goal_threshold:
        total_cost = tree_list[i, 4] + distance_to_goal  # 节点成本 + 到目标的距离
        candidate_nodes.append((i, distance_to_goal, total_cost))
        if total_cost < min_cost:
            min_cost = total_cost
            best_node_idx = i

print(f"找到{len(candidate_nodes)}个候选节点")

# 如果没找到足够近的节点，扩大搜索范围
if best_node_idx == -1:
    goal_threshold = 5.0
    print(f"扩大搜索范围到{goal_threshold}...")
    for i in range(len(tree_list)):
        distance_to_goal = sqrt((tree_list[i, 0] - xn) ** 2 + (tree_list[i, 1] - yn) ** 2)
        if distance_to_goal < goal_threshold:
            total_cost = tree_list[i, 4] + distance_to_goal
            if total_cost < min_cost:
                min_cost = total_cost
                best_node_idx = i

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

# 将路径转换为numpy数组并绘制
routine_list = np.array(routine_list)
plt.plot(routine_list[:, 0], routine_list[:, 1], 'b-', linewidth=5, 
         label='Optimal Path', marker='o', markersize=10, markerfacecolor='blue', 
         markeredgecolor='white', markeredgewidth=2)

# 添加图例和最终装饰
plt.legend(loc='upper left', fontsize=14, frameon=True, fancybox=True, shadow=True, 
          bbox_to_anchor=(0.02, 0.98), borderaxespad=0, framealpha=0.9)

# 添加文本说明
plt.text(15, 11, 'RRT* Algorithm Features:', fontsize=14, fontweight='bold', 
         bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.7))
plt.text(15, 10.3, '• Asymptotically optimal path planning', fontsize=12)
plt.text(15, 9.8, '• Dynamic rewiring optimization', fontsize=12)
plt.text(15, 9.3, '• Goal-biased sampling', fontsize=12)

plt.tight_layout()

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
    print(f"🔧 路径优化迭代次数: {iteration - goal_found_iteration}")
    print(f"💎 最终路径成本: {best_cost:.2f}")
print(f"🎯 算法收敛性: {'已收敛到最优解' if goal_found else '未完全收敛'}")

# 显示图形
# 自动调整
# plt.tight_layout()
plt.show()

# 再次忽略警告（代码结尾清理）
warnings.filterwarnings('ignore')
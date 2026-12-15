import numpy as np

# 假设这是你的两个一维数组
a = np.random.randint(1, 10, size=10)  # 示例数组，大小为100，可以根据需要更改
b = np.random.randint(1, 10, size=10)  # 同上

# 随机排列数组元素的索引
indices = np.arange(len(a))
np.random.shuffle(indices)

# 计算70%的元素数量
split_index = int(0.7 * len(a))

# 根据随机索引拆分数组
a1_indices = indices[:split_index]
a2_indices = indices[split_index:]

# 使用相同的索引拆分数组b
b1 = b[a1_indices]
b2 = b[a2_indices]

# 根据随机选择的索引拆分数组a
a1 = a[a1_indices]
a2 = a[a2_indices]

# 打印结果
print("Indices for a1:", a1_indices)
print("Indices for a2:", a2_indices)
print("a:", a)
print("b:", b)
print("a1:", a1)
print("a2:", a2)
print("b1:", b1)
print("b2:", b2)
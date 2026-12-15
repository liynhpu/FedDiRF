import random
import numpy as np
def generate_random_numbers(sum_value, number_of_values):
    valueArrays=[]
    values = [0] * number_of_values
    for i in range(number_of_values - 1):
        valueArray=[]
        values[i] = random.randint(0, sum_value - sum(values))
        if i==0:
            valueArray.append(0)
            valueArray.append(values[0])
            valueArrays.append(valueArray)
        else:
            valueArray.append(values[0])
            valueArray.append(values[0]+values[1])
            valueArrays.append(valueArray)
    values[-1] = sum_value - sum(values)
    valueArray=[]
    valueArray.append(values[0]+values[1])
    valueArray.append(sum_value)
    valueArrays.append(valueArray)
    return valueArrays
random_numbers=[]
# Generate 3 random numbers that add up to 200
for i in range(10):
    random_number = generate_random_numbers(200, 3)
    random_numbers.append(random_number)
print(random_numbers)
# 使用列表推导式进行转置
transposed_matrix = [[random_numbers[j][i] for j in range(len(random_numbers))] for i in range(len(random_numbers[0]))]

print(transposed_matrix)

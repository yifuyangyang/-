from numpy import *
import matplotlib.pyplot as plt
import operator

def createDataSet():
    group = array([[1.0, 1.1], [1.0, 1.0], [0, 0], [0, 0.1]])  # 修正原数组维度错误
    labels = ["A", "A", "B", "B"]
    return group, labels

def file2matrix(filename):
    fr = open(filename)
    array_olines = fr.readlines()
    number_lines = len(array_olines)
    return_mat = zeros((number_lines, 3))
    class_label_vector = []
    index = 0
    for line in array_olines:
        line = line.strip()
        list_from_line = line.split('\t')
        return_mat[index, :] = list_from_line[0:3]
        class_label_vector.append(int(list_from_line[-1]))
        index += 1
    return return_mat, class_label_vector


file_path = r"C:\Users\Administrator\Desktop\lesson1\datingTestSet2.txt"
dating_data_mat, dating_labels = file2matrix(file_path)

plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

fig = plt.figure()
ax = fig.add_subplot(111)  
ax.scatter(dating_data_mat[:,1], dating_data_mat[:,2], 15.0*array(dating_labels), 15.0*array(dating_labels))
ax.set_xlabel('玩游戏时间百分比')
ax.set_ylabel('每周消费冰淇淋公升数')
ax.set_title('特征关系散点图')
# plt.show()  # 如需显示散点图可取消注释


def autoNorm(dataSet):
    minVals = dataSet.min(0)
    maxVals = dataSet.max(0)
    ranges = maxVals - minVals
    normDataSet = zeros(shape(dataSet))
    m = dataSet.shape[0]
    normDataSet = dataSet - tile(minVals, (m, 1))
    normDataSet = normDataSet / tile(ranges, (m, 1))
    return normDataSet, ranges, minVals


def classify0(inX, dataSet, labels, k):
    """KNN核心分类函数"""
    # 1. 计算欧氏距离
    dataSetSize = dataSet.shape[0]
    diffMat = tile(inX, (dataSetSize, 1)) - dataSet  # 输入向量与所有样本的差值矩阵
    sqDiffMat = diffMat **2  # 差值平方
    sqDistances = sqDiffMat.sum(axis=1)  # 每行求和（距离平方）
    distances = sqDistances** 0.5  # 开方得欧氏距离
    
    # 2. 按距离排序（返回索引）
    sortedDistIndicies = distances.argsort()
    
    # 3. 统计前k个样本的标签
    classCount = {}
    for i in range(k):
        voteIlabel = labels[sortedDistIndicies[i]]
        classCount[voteIlabel] = classCount.get(voteIlabel, 0) + 1  # 标签计数
    
    # 4. 排序并返回出现次数最多的标签
    sortedClassCount = sorted(classCount.items(), key=operator.itemgetter(1), reverse=True)
    return sortedClassCount[0][0]


def datingClassTest():
    """测试分类器准确率"""
    hoRatio = 0.5  # 测试集比例（50%数据用于测试）
    datingDataMat, datingLabels = file2matrix(file_path)
    normMat, ranges, minVals = autoNorm(datingDataMat)
    m = normMat.shape[0]
    numTestVecs = int(m * hoRatio)  # 测试样本数量
    errorCount = 0.0
    
    for i in range(numTestVecs):
        # 用后50%数据作为训练集，前50%作为测试集
        classifierResult = classify0(
            normMat[i, :],        # 测试样本
            normMat[numTestVecs:m, :],  # 训练样本
            datingLabels[numTestVecs:m],  # 训练标签
            3                     # k值
        )
        print(f"预测标签: {classifierResult}, 实际标签: {datingLabels[i]}")
        if classifierResult != datingLabels[i]:
            errorCount += 1.0
    
    print(f"\n总错误数: {int(errorCount)}")
    print(f"错误率: {errorCount / float(numTestVecs):.2%}")


def classify_person():
    """交互式输入特征并进行分类"""
    resultList = ['不喜欢', '一般喜欢', '很喜欢']  # 标签对应关系
    
    # 获取用户输入
    try:
        ffMiles = float(input("请输入每年飞行常客里程数: "))
        percentTats = float(input("请输入玩视频游戏所耗时间百分比: "))
        iceCream = float(input("请输入每周消费的冰淇淋公升数: "))
    except ValueError:
        print("输入错误！请输入数字。")
        return
    
    # 加载数据并归一化
    datingDataMat, datingLabels = file2matrix(file_path)
    normMat, ranges, minVals = autoNorm(datingDataMat)
    
    # 处理输入数据（归一化）
    inArr = array([ffMiles, percentTats, iceCream])
    normInArr = (inArr - minVals) / ranges  # 与训练数据保持一致的归一化方式
    
    # 分类预测
    classifierResult = classify0(normInArr, normMat, datingLabels, 3)
    print(f"\n预测结果：你对这个人的印象可能是 {resultList[classifierResult - 1]}")


# 主程序：死循环调用交互式分类函数
if __name__ == "__main__":
    while True:
        classify_person()
        # 询问是否继续
        choice = input("\n是否继续查询？(y/n): ").strip().lower()
        if choice != 'y':
            print("程序结束！")
            break

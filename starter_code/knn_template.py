from numpy import *
import matplotlib.pyplot as plt
import operator

def createDataSet():
    """创建一个简单的测试数据集"""
    group = array([[1.0, 1.1], [1.0, 1.0], [0, 0], [0, 0.1]])
    labels = ["A", "A", "B", "B"]
    return group, labels

def file2matrix(filename):
    """从文件中读取数据并转换为特征矩阵和标签向量"""
    try:
        fr = open(filename)
    except FileNotFoundError:
        print(f"错误：找不到文件 {filename}")
        print("请确保数据文件与脚本在同一目录下，或修改正确的文件路径")
        exit(1)
        
    array_olines = fr.readlines()  # 从文件中读取所有行
    number_lines = len(array_olines)
    return_mat = zeros((number_lines, 3))  # 创建返回矩阵
    class_label_vector = []
    index = 0
    
    for line in array_olines:
        line = line.strip()  # 去除首尾空格
        list_from_line = line.split('\t')  # 按制表符分割
        return_mat[index, :] = list_from_line[0:3]  # 取前3列作为特征
        class_label_vector.append(int(list_from_line[-1]))  # 最后一列作为标签
        index += 1
    
    return return_mat, class_label_vector


# 修改文件路径为当前目录下的文件，避免绝对路径问题
file_path = "datingTestSet2.txt"  # 只需将文件放在与脚本相同的文件夹中

# 尝试读取数据，增加错误处理
try:
    dating_data_mat, dating_labels = file2matrix(file_path)
except Exception as e:
    print(f"读取数据时出错：{e}")
    exit(1)

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

# 绘制特征散点图
fig = plt.figure()
ax = fig.add_subplot(111)  
ax.scatter(dating_data_mat[:,1], dating_data_mat[:,2], 
           15.0*array(dating_labels), 15.0*array(dating_labels))
ax.set_xlabel('玩视频游戏所耗时间百分比')
ax.set_ylabel('每周消费的冰淇淋公升数')
ax.set_title('特征关系散点图')
# plt.show()  # 如果需要显示图形，可以取消注释


def autoNorm(dataSet):
    """数据归一化处理，将特征值缩放到[0,1]范围"""
    minVals = dataSet.min(0)  # 计算每列的最小值
    maxVals = dataSet.max(0)  # 计算每列的最大值
    ranges = maxVals - minVals  # 计算每列数据的范围
    normDataSet = zeros(shape(dataSet))  # 创建同形状的零矩阵
    m = dataSet.shape[0]  # 获取数据集的行数
    
    # 归一化公式: (原始值 - 最小值) / 范围
    normDataSet = dataSet - tile(minVals, (m, 1))
    normDataSet = normDataSet / tile(ranges, (m, 1))
    
    return normDataSet, ranges, minVals


def classify0(inX, dataSet, labels, k):
    """
    KNN分类核心算法
    参数:
        inX: 待分类的输入向量
        dataSet: 训练数据集
        labels: 训练数据集的标签
        k: 近邻的数量
    返回:
        分类结果
    """
    # 计算欧式距离
    dataSetSize = dataSet.shape[0]
    diffMat = tile(inX, (dataSetSize, 1)) - dataSet  # 计算差值
    sqDiffMat = diffMat ** 2  # 平方差
    sqDistances = sqDiffMat.sum(axis=1)  # 平方和
    distances = sqDistances ** 0.5  # 开方得到距离
    
    # 按距离从小到大排序
    sortedDistIndicies = distances.argsort()
    
    # 选择距离最近的k个点并投票
    classCount = {}
    for i in range(k):
        voteIlabel = labels[sortedDistIndicies[i]]
        classCount[voteIlabel] = classCount.get(voteIlabel, 0) + 1
    
    # 排序并返回出现次数最多的类别
    sortedClassCount = sorted(classCount.items(), 
                             key=operator.itemgetter(1), 
                             reverse=True)
    return sortedClassCount[0][0]


def datingClassTest():
    """测试分类器的准确率"""
    hoRatio = 0.50  # 测试集比例，使用50%的数据作为测试集
    datingDataMat, datingLabels = file2matrix(file_path)  # 读取数据
    normMat, ranges, minVals = autoNorm(datingDataMat)  # 归一化
    m = normMat.shape[0]  # 数据总数
    numTestVecs = int(m * hoRatio)  # 测试集数量
    errorCount = 0.0  # 错误计数
    
    for i in range(numTestVecs):
        # 分类预测
        classifierResult = classify0(normMat[i, :], 
                                    normMat[numTestVecs:m, :],
                                    datingLabels[numTestVecs:m], 3)
        print(f"预测结果: {classifierResult}, 实际结果: {datingLabels[i]}")
        
        if classifierResult != datingLabels[i]:
            errorCount += 1.0
    
    # 计算并输出错误率
    error_rate = errorCount / float(numTestVecs)
    print(f"错误率: {error_rate:.2%}")
    return error_rate


def classify_person():
    """交互式输入三项特征，进行KNN分类并输出结果"""
    resultList = ['不喜欢', '一般喜欢', '非常喜欢']
    
    # 获取用户输入
    percentTats = float(input("玩视频游戏所耗时间百分比? "))
    ffMiles = float(input("每年获得的飞行常客里程数? "))
    iceCream = float(input("每周消费的冰淇淋公升数? "))
    
    # 读取数据并归一化
    datingDataMat, datingLabels = file2matrix(file_path)
    normMat, ranges, minVals = autoNorm(datingDataMat)
    
    # 准备输入数据并归一化
    inArr = array([ffMiles, percentTats, iceCream])
    normInput = (inArr - minVals) / ranges
    
    # 进行分类预测
    classifierResult = classify0(normInput, normMat, datingLabels, 3)
    
    # 输出结果
    print(f"你对这个人的印象可能是: {resultList[classifierResult - 1]}")


# 主程序入口
if __name__ == "__main__":
    # 显示散点图
    plt.show()
    
    # 测试分类器
    print("分类器测试结果：")
    datingClassTest()
    
    # 死循环进行交互式分类
    print("\n开始交互式分类（按Ctrl+C退出）")
    while True:
        try:
            classify_person()
        except KeyboardInterrupt:
            print("\n程序已退出")
            break
        except ValueError:
            print("输入错误，请输入数字！")
        except Exception as e:
            print(f"发生错误：{e}")
    
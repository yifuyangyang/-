from numpy import*
import matplotlib.pyplot as plt
import operator

def createDataSet():
    group=array([[1.0,1,1],[1.0,1.0],[0,0],[0,0.1]])
    labels=["A","A","B","B"]
    return group,labels

def file2matrix(filename):
    fr=open(filename)   #打开文件
    array_olines=fr.readlines() #从文件中读取一行
    number_lines=len(array_olines) 
    return_mat=zeros((number_lines,3))
    class_label_vector=[]
    index=0
    for line in array_olines:
        line=line.strip()
        list_from_line=line.split('\t')
        return_mat[index,:]=list_from_line[0:3]
        class_label_vector.append(int(list_from_line[-1]))
        index+=1
    return return_mat,class_label_vector


file_path = r"D:\code\py\lesson\-test-1\datingTestSet2.txt"
dating_data_mat, dating_labels = file2matrix(file_path)

plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

fig=plt.figure()
#图形中添加一个子图
#第一个数字 "1"：将图形划分为 1 行
#第二个数字 "1"：将图形划分为 1 列
#第三个数字 "1"：选择第 1 个（也是唯一的一个）子图位置
ax=fig.add_subplot(111)  

#scatter 绘制散点图
#选择第二列作为图的x轴，选择第三列作为y轴
ax.scatter(dating_data_mat[:,1],dating_data_mat[:,2])
#第三个参数调整点的大小，第四个参数控制点的颜色
ax.scatter(dating_data_mat[:,1],dating_data_mat[:,2],15.0*array(dating_labels),15.0*array(dating_labels))
ax.set_xlabel('第二特征')
ax.set_ylabel('第三特征')
ax.set_title('特征关系散点图')
#plt.show()


def autoNorm(dataSet):
    #数据进行归一化

    minVals = dataSet.min(0) # 计算每列的最小值
    maxVals = dataSet.max(0)  # 计算每列的最大值
    ranges = maxVals - minVals  # 计算每列数据的范围（最大值-最小值）
    normDataSet = zeros(shape(dataSet))    # 创建一个与原始数据集形状相同的零矩阵，用于存储归一化后的数据
    m = dataSet.shape[0]     # 获取数据集的行数
    normDataSet = dataSet - tile(minVals, (m, 1))   # 将原始数据减去最小值（使用tile函数将minVals复制m行，使其形状与dataSet匹配）
    normDataSet = normDataSet/tile(ranges, (m, 1))     # 将减去最小值后的数据除以范围，实现归一化到[0,1]范围
    return normDataSet, ranges, minVals   # 返回归一化后的数据集、每列的范围和每列的最小值
def classify0(inX, dataSet, labels, k):
    """
    KNN 分类器核心代码。

    参数:
        inX:      需要分类的样本（1×N）
        dataSet:  训练数据集（M×N）
        labels:   训练数据对应的标签列表，长度为 M
        k:        选择距离最近的 k 个样本

    返回:
        预测得到的类别标签
    """
    # 1. 计算 inX 到所有样本的欧氏距离
    dataSetSize = dataSet.shape[0]
    diffMat = tile(inX, (dataSetSize, 1)) - dataSet
    sqDiffMat = diffMat ** 2
    sqDistances = sqDiffMat.sum(axis=1)
    distances = sqDistances ** 0.5

    # 2. 从小到大排序，得到排序后的下标
    sortedDistIndices = distances.argsort()

    # 3. 统计前 k 个样本的标签出现次数
    classCount = {}
    for i in range(k):
        voteIlabel = labels[sortedDistIndices[i]]
        classCount[voteIlabel] = classCount.get(voteIlabel, 0) + 1

    # 4. 返回出现次数最多的那个标签
    sortedClassCount = sorted(
        classCount.items(),
        key=operator.itemgetter(1),
        reverse=True
    )
    return sortedClassCount[0][0]


def datingClassTest():
    """
    使用留出法（hold-out）测试约会数据集的 KNN 分类效果。
    这里采用 50% 作为测试集。
    """
    hoRatio = 0.5  # 测试集比例
    normMat, ranges, minVals = autoNorm(dating_data_mat)
    m = normMat.shape[0]
    numTestVecs = int(m * hoRatio)
    errorCount = 0.0

    for i in range(numTestVecs):
        classifierResult = classify0(
            normMat[i, :],
            normMat[numTestVecs:m, :],
            dating_labels[numTestVecs:],
            3
        )
        print(f"预测结果: {classifierResult}, 真实类别: {dating_labels[i]}")
        if classifierResult != dating_labels[i]:
            errorCount += 1.0

    print(f"总测试样本数: {numTestVecs}")
    print(f"错误个数: {int(errorCount)}")
    print(f"错误率: {errorCount / float(numTestVecs):.3f}")


def classify_person():
    """
    交互式输入三项特征，使用 KNN 对“约会对象”进行分类。
    返回给你的印象评价。
    """
    resultList = ['不喜欢', '一般喜欢', '非常喜欢']

    # 输入三项特征（顺序要与数据集一致）
    percentTats = float(input("玩电子游戏所耗时间百分比: "))
    ffMiles = float(input("每年获得的飞行常客里程数: "))
    iceCream = float(input("每周消费的冰淇淋公升数: "))

    inArr = array([ffMiles, percentTats, iceCream])

    # 对整体数据归一化
    normMat, ranges, minVals = autoNorm(dating_data_mat)
    # 对输入数据做同样的归一化
    normInArr = (inArr - minVals) / ranges

    classifierResult = classify0(normInArr, normMat, dating_labels, 3)

    print("你对这个人的印象可能是：", resultList[classifierResult - 1])


# —— 主程序入口 —— #
if __name__ == "__main__":
    # 先做一次测试，看看整体错误率
    print("首先对约会数据集做一次测试：")
    datingClassTest()
    print("-" * 40)

    # 然后进入交互式的“约会对象”分类
    while True:
        classify_person()
        again = input("是否继续测试一个新的人？(y/n)：").strip().lower()
        if again != 'y':
            print("程序结束，再见～")
            break

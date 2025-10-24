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


file_path = r"C:\Users\Administrator\Desktop\lesson1\datingTestSet2.txt"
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

def datingClassTest():
    # 使用留出法：设置测试集比例（hold-out比例），这里使用50%的数据作为测试集
    try:
        # 设置测试集比例
        hoRatio = 0.50
        # 归一化数据
        normMat, ranges, minVals = autoNorm(dating_data_mat)
        m = normMat.shape[0]
        # 计算测试集数量
        numTestVecs = int(m * hoRatio)
        
        errorCount = 0.0
        
        # 对测试集中的每个样本进行分类
        for i in range(numTestVecs):
            # 使用KNN分类器进行分类
            classifierResult = classify0(normMat[i, :], normMat[numTestVecs:m, :], dating_labels[numTestVecs:m], 3)
            # 输出分类结果和实际标签
            print("分类结果: %d, 真实标签: %d" % (classifierResult, dating_labels[i]))
            # 如果分类错误，增加错误计数
            if (classifierResult != dating_labels[i]):
                errorCount += 1.0
        
        # 计算错误率
        print("总错误数: %d" % errorCount)
        print("总测试数: %d" % numTestVecs)
        print("错误率: %f" % (errorCount/float(numTestVecs)))
    except Exception as e:
        print("测试过程中出现错误:", e)
#datingClassTest()

def classify0(inX, dataSet, labels, k):
   #KNN分类核心代码
    dataSetSize = dataSet.shape[0]
    diffMat = tile(inX, (dataSetSize, 1)) - dataSet
    sqDiffMat = diffMat**2
    sqDistances = sqDiffMat.sum(axis=1)
    distances = sqDistances**0.5
    sortedDistIndicies = distances.argsort()
    classCount = {}
    for i in range(k):
        voteIlabel = labels[sortedDistIndicies[i]]
        classCount[voteIlabel] = classCount.get(voteIlabel, 0) + 1
    sortedClassCount = sorted(classCount.items(), key=operator.itemgetter(1), reverse=True)
    return sortedClassCount[0][0]
def classify_person():
    """
    交互式输入三项特征，使用约会数据集做 KNN 分类，并输出印象结果。
    """
    try:
        # 获取用户输入的三个特征值
        percentTats = float(input("玩视频游戏消耗的时间百分比: "))
        ffMiles = float(input("每年飞行常客里程数: "))
        iceCream = float(input("每周消费冰淇淋公升数: "))
        
        # 设置K值
        k = 3
        
        # 归一化数据
        normMat, ranges, minVals = autoNorm(dating_data_mat)
        
        # 构造输入向量
        inArr = array([ffMiles, percentTats, iceCream])
        
        # 对输入向量进行归一化
        inArr = (inArr - minVals) / ranges
        
        # 使用KNN分类器进行分类
        classifierResult = classify0(inArr, normMat, dating_labels, k)
        
        # 输出结果
        result_list = ['不喜欢', '一般喜欢', '很喜欢']
        print("你对这个人的印象是: ", result_list[classifierResult - 1])
    except Exception as e:
        print("分类过程中出现错误:", e)

# 尝试读取数据文件
try:
    file_path = r"C:\Users\戴怡广\Documents\GitHub\-\datingTestSet2.txt"
    dating_data_mat, dating_labels = file2matrix(file_path)
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
    plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

    # 绘制散点图
    fig = plt.figure()
    # 图形中添加一个子图
    ax = fig.add_subplot(111)  
    # scatter 绘制散点图，选择第二列作为图的x轴，选择第三列作为y轴
    ax.scatter(dating_data_mat[:, 1], dating_data_mat[:, 2], 15.0*array(dating_labels), 15.0*array(dating_labels))
    ax.set_xlabel('第二特征')
    ax.set_ylabel('第三特征')
    ax.set_title('特征关系散点图')
    # plt.show()
except Exception as e:
    print("读取数据文件时出现错误:", e)
    dating_data_mat = None
    dating_labels = None

# —— 死循环调用 ——
if __name__ == "__main__":
    while True:
        try:
            choice = input("请选择功能：1-测试分类器准确率 2-交互式分类 3-退出: ")
            if choice == '1':
                datingClassTest()
            elif choice == '2':
                classify_person()
            elif choice == '3':
                break
            else:
                print("无效选择，请重新输入")
        except KeyboardInterrupt:
            print("\n程序已退出")
            break
        except Exception as e:
            print("程序执行出错:", e)
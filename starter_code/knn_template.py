from numpy import *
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
ax=fig.add_subplot(111)  
ax.scatter(dating_data_mat[:,1],dating_data_mat[:,2])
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
    normDataSet = dataSet - tile(minVals, (m, 1))   # 将原始数据减去最小值
    normDataSet = normDataSet/tile(ranges, (m, 1))     # 将减去最小值后的数据除以范围，实现归一化到[0,1]范围
    return normDataSet, ranges, minVals   # 返回归一化后的数据集、每列的范围和每列的最小值

def classify0(inX, dataSet, labels, k):
    # KNN分类核心代码
    dataSetSize = dataSet.shape[0]  # 获取数据集的行数
    # 计算距离
    diffMat = tile(inX, (dataSetSize, 1)) - dataSet  # 将输入向量复制成与数据集相同行数，然后相减
    sqDiffMat = diffMat ** 2  # 计算差值的平方
    sqDistances = sqDiffMat.sum(axis=1)  # 按行求和，得到平方距离
    distances = sqDistances ** 0.5  # 开方得到欧氏距离
    
    # 对距离进行排序，返回索引
    sortedDistIndicies = distances.argsort()
    
    # 统计前k个最近邻居的类别
    classCount = {}
    for i in range(k):
        voteIlabel = labels[sortedDistIndicies[i]]
        classCount[voteIlabel] = classCount.get(voteIlabel, 0) + 1
    
    # 对统计结果进行排序，返回出现次数最多的类别
    sortedClassCount = sorted(classCount.items(), key=operator.itemgetter(1), reverse=True)
    return sortedClassCount[0][0]

def datingClassTest():
    # 使用留出法：设置测试集比例（hold-out比例），这里使用10%的数据作为测试集
    hoRatio = 0.10  # 测试集比例
    datingDataMat, datingLabels = file2matrix(file_path)  # 加载数据
    normMat, ranges, minVals = autoNorm(datingDataMat)  # 归一化数据
    m = normMat.shape[0]  # 总样本数
    numTestVecs = int(m * hoRatio)  # 测试样本数量
    errorCount = 0.0  # 错误计数
    
    print("开始测试...")
    for i in range(numTestVecs):
        # 使用KNN进行分类预测
        classifierResult = classify0(normMat[i,:], normMat[numTestVecs:m,:], 
                                   datingLabels[numTestVecs:m], 3)
        print(f"分类器返回: {classifierResult}, 真实答案: {datingLabels[i]}")
        
        if classifierResult != datingLabels[i]:
            errorCount += 1.0
    
    print(f"总错误数: {errorCount}")
    print(f"总错误率: {errorCount/float(numTestVecs)}")
    return errorCount/float(numTestVecs)

def classify_person():
    """
    交互式输入三项特征，使用约会数据集做 KNN 分类，并输出印象结果。
    """
    # 结果列表
    result_list = ['不喜欢', '有点喜欢', '非常喜欢']
    
    # 获取用户输入
    print("\n请输入您的约会对象信息：")
    ffMiles = float(input("每年获得的飞行常客里程数: "))
    percentTats = float(input("玩视频游戏所耗时间百分比: "))
    iceCream = float(input("每周消费的冰淇淋公升数: "))
    
    # 加载并准备数据
    datingDataMat, datingLabels = file2matrix(file_path)
    normMat, ranges, minVals = autoNorm(datingDataMat)
    
    # 创建输入数组并归一化
    inArr = array([ffMiles, percentTats, iceCream])
    normInArr = (inArr - minVals) / ranges
    
    # 进行分类预测
    classifierResult = classify0(normInArr, normMat, datingLabels, 3)
    
    print(f"\n你对这个人的印象可能是: {result_list[classifierResult-1]}")

# —— 死循环调用 ——
if __name__ == "__main__":
    while True:
        print("\n=== 约会对象分类系统 ===")
        print("1. 测试分类器准确率")
        print("2. 对约会对象进行分类")
        print("3. 退出")
        
        choice = input("请选择操作 (1-3): ")
        
        if choice == '1':
            datingClassTest()
        elif choice == '2':
            classify_person()
        elif choice == '3':
            print("再见！")
            break
        else:
            print("无效选择，请重新输入！")

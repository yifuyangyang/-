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



plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

'''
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
'''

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
    # 加载数据
    try:
        datingDataMat, datingLabels = file2matrix('datingTestSet2.txt')
        normMat, ranges, minVals = autoNorm(datingDataMat)
        m = normMat.shape[0]
        numTestVecs = int(m * 0.1)  # 测试集占10%
        errorCount = 0.0
        
        for i in range(numTestVecs):
            classifierResult = classify0(normMat[i, :], normMat[numTestVecs:m, :], 
                                       datingLabels[numTestVecs:m], 3)
            print("分类器返回: %d, 真实答案: %d" % (classifierResult, datingLabels[i]))
            if (classifierResult != datingLabels[i]):
                errorCount += 1.0
                
        print("总错误率: %f" % (errorCount/float(numTestVecs)))
        print(errorCount)
    except FileNotFoundError:
        print("未找到数据文件，请确保datingTestSet2.txt在当前目录中")

#datingClassTest()

def classify0(in_x, data_set, labels, k):
    #KNN分类核心代码
    # 获取训练样本的数量
    data_set_size = data_set.shape[0]  
    
    # 计算待分类样本与所有训练样本之间的差值
    # tile函数将in_x复制data_set_size行，然后减去所有的训练样本，得到差值矩阵
    diff_mat = tile(in_x, (data_set_size, 1)) - data_set
    
    # 计算欧氏距离
    sq_diff_mat = diff_mat ** 2  # 将差值进行平方运算
    
    # 按行求和，得到每个样本与待分类样本的距离的平方
    sq_distances = sq_diff_mat.sum(axis=1) 
    
    # 开根号得到真正的欧氏距离（越小表示越相似）
    distances = sq_distances ** 0.5  
    
    # 对距离进行排序，argsort返回的是排序后的索引位置
    # 例如：[3,1,2] -> [1,2,0] 表示原来第1个元素最小，第2个元素第二小...
    sorted_dist_indices = distances.argsort()
    
    # 统计前k个近邻中各类别的出现次数（这就是"投票"过程）
    class_count = {}
    for i in range(k):  # 循环k次，查看k个最相似的样本
        # 获取第i个近邻的标签（因为sorted_dist_indices[i]是第i近的样本在原数组中的位置）
        vote_label = labels[sorted_dist_indices[i]]  
        
        # 统计该标签出现的次数，get方法如果找不到就返回默认值0
        class_count[vote_label] = class_count.get(vote_label, 0) + 1  
    
    # 按照出现次数降序排列（票数多的排前面）
    # key=operator.itemgetter(1) 表示按照元组的第二个元素（即票数）排序
    # reverse=True 表示降序排列
    sorted_class_count = sorted(class_count.items(), 
                               key=operator.itemgetter(1), reverse=True)
    
    # 返回出现次数最多的类别作为分类结果（票数最多的就是预测结果）
    return sorted_class_count[0][0]

def classify_person():
    """
    交互式输入三项特征，使用约会数据集做 KNN 分类，并输出印象结果。
    """
    try:
        # 首先加载训练数据
        datingDataMat, datingLabels = file2matrix('datingTestSet2.txt')
        normMat, ranges, minVals = autoNorm(datingDataMat)
        
        # 定义结果标签 
        # 1='不喜欢', 2='一般喜欢', 3='很喜欢'
        result_list = ['不喜欢', '一般喜欢', '很喜欢']
        
        # 获取用户输入 - 让用户输入自己的信息
        percent_tats = float(input("玩视频游戏消耗时间百分比:"))  # 输入数字并转换为浮点数
        ff_miles = float(input("每年飞行常客里程数:"))
        ice_cream = float(input("每周消费冰淇淋公升数:"))
        
        # 构造输入向量 - 把用户的输入整理成我们需要的形式
        input_array = array([ff_miles, percent_tats, ice_cream])
        
        # 对输入数据进行归一化 - 和训练数据使用相同的归一化参数
        # 这样保证新数据和训练数据在同一标准下比较
        norm_input = (input_array - minVals) / ranges
        
        # 进行分类预测 
        classifier_result = classify0(norm_input, normMat, datingLabels, 3)
        
        # 输出预测结果 - 把数字结果转换为人类能理解的文字
        print(f"你可能会对这个人: {result_list[int(classifier_result) - 1]}")
    except FileNotFoundError:
        print("未找到数据文件，请确保datingTestSet2.txt在当前目录中")
    except Exception as e:
        print(f"发生错误: {e}")

def main():
    print("KNN分类器演示程序")
    print("请选择操作:")
    print("1. 测试分类器准确率")
    print("2. 手动输入数据进行分类")
    print("3. 退出")
    
    while True:
        try:
            choice = input("请输入选项 (1/2/3): ")
            if choice == '1':
                datingClassTest()
            elif choice == '2':
                classify_person()
            elif choice == '3':
                break
            else:
                print("无效选项，请重新输入")
        except KeyboardInterrupt:
            print("\n程序已退出")
            break
        except Exception as e:
            print(f"发生错误: {e}")

# —— 死循环调用 ——
if __name__ == "__main__":
    main()
@@ -1,77 +1,128@@
从 numpy 导入*
从 numpy 导入 *
import matplotlib 中。pyplot 作为 plt
导入运算符

def createDataSet（） 中：
    group=array（[[1.0,1,1]，[1.0,1.0]，[0,0]，[0,0.1]])
    标签=[“A”，“A”，“B”，“B”]
    返回组，标签
    组 = 数组（[[1.0， 1.1]， [1.0， 1.0]， [0， 0]， [0， 0.1]]） # 修正原数组维度不一致问题
    标签 = [“A”， “A”， “B”， “B”]
    返回组， 标签

def file2matrix（文件名）：
    fr=open（文件名）#打开文件
    array_olines=fr。readlines（） #从文件中读取一行
    number_lines=len（array_olines) 
    return_mat=零（（number_lines，3))
    class_label_vector=[]
    索引=0
    fr = open（文件名)
    array_olines = fr。读取线()
    number_lines = len（array_olines)
    return_mat = 零（（number_lines， 3))
    class_label_vector = []
    索引 = 0
    对于array_olines中的行：
        line=line。带()
        list_from_line=线。split（'\t')
        return_mat[索引，：]=list_from_line[0：3]
        line = 线。带()
        list_from_line = 线。split（'\t')
        return_mat[索引， ：] = list_from_line[0：3]
        class_label_vector。append（int（list_from_line[-1]))
        指数+=1
    返回return_mat，class_label_vector
        索引 += 1
    返回return_mat、class_label_vector


# 数据可视化（可选执行）
file_path = r“C：\Users\Administrator\Desktop\lesson1\datingTestSet2.txt”
dating_data_mat，dating_labels = file2matrix（file_path)

PLT。rcParams['font.sans-serif'] = ['SimHei'] # 使用黑体
PLT。rcParams['axes.unicode_minus'] = False # 解决负号显示问题

图=PLT。数字()
#图形中添加一个子图
#第一个数字 "1"：将图形划分为 1 行
#第二个数字 "1"：将图形划分为 1 列
#第三个数字 "1"：选择第 1 个（也是唯一的一个）子图位置
ax=图。add_subplot（111）)  

#scatter 绘制散点图
#选择第二列作为图的x轴，选择第三列作为y轴
斧头。分散（dating_data_mat[：，1]，dating_data_mat[：，2])
#第三个参数调整点的大小，第四个参数控制点的颜色
斧头。scatter（dating_data_mat[：，1]，dating_data_mat[：，2]，15.0*array（dating_labels），15.0*array（dating_labels))
斧头。set_xlabel（“第二特征”)
斧头。set_ylabel（'第三特征')
PLT。rcParams['font.sans-serif'] = ['SimHei']
PLT。rcParams['axes.unicode_minus'] = 错误

图 = PLT。数字()
axe = 图。add_subplot（111）)
斧头。散点（dating_data_mat[：， 1]， dating_data_mat[：， 2]，
           15.0*数组（dating_labels）、15.0*数组（dating_labels))
斧头。set_xlabel（'玩视频游戏所耗时间百分比')
斧头。set_ylabel（'每周消费的冰淇淋公升数')
斧头。set_title（'特征关系散点图')
#plt.show（）
# plt.show（） # 取消注释可显示散点图


def autoNorm（数据集）：
    #数据进行归一化

    minVals = 数据集。min（0） # 计算每列的最小值
    maxVals = 数据集。max（0） # 计算每列的最大值
    ranges = maxVals - minVals # 计算每列数据的范围（最大值-最小值）
    normDataSet = zeros（shape（dataSet）） # 创建一个与原始数据集形状相同的零矩阵，用于存储归一化后的数据
    m = 数据集。shape[0] # 获取数据集的行数
    normDataSet = dataSet - tile（minVals， （m， 1）） # 将原始数据减去最小值（使用tile函数将minVals复制m行，使其形状与dataSet匹配）
    normDataSet = normDataSet/tile（ranges， （m， 1）） # 将减去最小值后的数据除以范围，实现归一化到[0,1]范围
    return normDataSet, ranges, minVals   # 返回归一化后的数据集、每列的范围和每列的最小值

def datingClassTest():
    # 使用留出法：设置测试集比例（hold-out比例），这里使用50%的数据作为测试集
    minVals = dataSet.min(0)
    maxVals = dataSet.max(0)
    ranges = maxVals - minVals
    normDataSet = zeros（shape（dataSet))
    m = 数据集。形状[0]
    normDataSet = dataSet - tile（minVals， （m， 1))
    normDataSet = normDataSet / tile（范围， （m， 1))
    返回 normDataSet、ranges、minVals

#datingClassTest（）

def classify0（inX， dataSet， labels， k）：
   #KNN分类核心代码
    “”“KNN核心分类函数”“”
    dataSetSize = 数据集。形状[0]
    # 计算欧氏距离
    diffMat = tile（inX， （dataSetSize， 1）） - 数据集
    sqDiffMat = 差异Mat **2
    sqDistances = sqDiffMat。sum（轴=1)
    距离 = 平方距离** 0.5
    # 距离排序（返回索引）
    sortedDistIndicies = 距离。argsort()
    # 统计前k个近邻的标签
    类计数 = {}
    对于 Range（K） 中的 i：
        voteIlabel = 标签[sortedDistIndicies[i]]
        classCount[voteIlabel] = classCount 的 classCount。get（voteIlabel， 0） + 1
    # 排序并返回最可能的标签
    sortedClassCount = sorted（classCount.items（）、
                             key=运算符。itemgetter（1），
                             反向=True)
    返回 sortedClassCount[0][0]

def classify_person（） 的定义：
    """
交互式输入三项特征，使用约会数据集做 KNN 分类，并输出印象结果。
    """

def datingClassTest（） 的代码：
    “”“测试KNN分类器的准确率”“”
    hoRatio = 0.5 # 测试集比例（50%数据用于测试）
    datingDataMat， datingLabels = file2matrix（file_path)
    normMat， ranges， minVals = autoNorm（datingDataMat)
    m = 规范垫。形状[0]
    numTestVecs = int（m * hoRatio） # 测试样本数量
    错误计数 = 0.0

    对于 i in range（numTestVecs）：
        # 用后50%数据作为训练集，前50%作为测试集
        分类器结果 = classify0（normMat[i， ：]，
                                    normMat[numTestVecs：m， ：]，
                                    datingLabels[numTestVecs：m]，
                                    3） # k=3
        print（f“预测类别： {classifierResult}， 实际类别： {datingLabels[i]}”)
        如果 classifierResult ！= datingLabels[i]：
            错误计数 += 1.0

    print（f“\n总错误率： {errorCount / float（numTestVecs）：.2%}”)


# —— 死循环调用 ——
def classify_person（） 的定义：
    """交互式输入特征，预测约会对象印象"""
    resultList = ['不喜欢'， '一般'， '很喜欢'] # 标签对应关系

    # 获取用户输入
    ffMiles = float（input（“每年飞行常客里程数： ”))
    percentTats = float（input（“玩视频游戏时间百分比： ”))
    iceCream = float（input（“每周消费冰淇淋公升数： ”))

    # 加载数据并归一化
    datingDataMat， datingLabels = file2matrix（file_path)
    normMat， ranges， minVals = autoNorm（datingDataMat)

    # 处理输入数据（归一化）
    inArr = 数组（[ffMiles， percentTats， iceCream])
    normInArr = （inArr - minVals） / ranges # 用训练集的归一化参数处理输入

    # 预测结果
    classifierResult = classify0（normInArr， normMat， datingLabels， 3)
    print（f“\n你对这个人的印象可能是： {resultList[classifierResult - 1]}”)


# 死循环调用交互式分类功能
if __name__ == “__main__”：
    而 True：
        classify_person()
        # 询问是否继续
        again = input（“\n是否继续预测？（输入y继续，其他键退出）： ”)
        如果再一次。lower（） ！= 'y'：
            print（“程序已退出，谢谢使用！”)
            

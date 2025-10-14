from numpy import *
import matplotlib.pyplot as plt
import operator


def createDataSet():
    group = array([[1.0, 1, 1], [1.0, 1.0], [0, 0], [0, 0.1]])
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


file_path = r"C:\Users\E507\Desktop\datingTestSet2.txt"
dating_data_mat, dating_labels = file2matrix(file_path)

plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False    

fig = plt.figure()
ax = fig.add_subplot(111)  

ax.scatter(dating_data_mat[:, 1], dating_data_mat[:, 2])
ax.scatter(dating_data_mat[:, 1], dating_data_mat[:, 2], 15.0 * array(dating_labels), 15.0 * array(dating_labels))
ax.set_xlabel('第二特征')
ax.set_ylabel('第三特征')
ax.set_title('特征关系散点图')
# plt.show()  # 若要显示散点图，可取消注释


def autoNorm(dataSet):
    minVals = dataSet.min(0)
    maxVals = dataSet.max(0)
    ranges = maxVals - minVals
    normDataSet = zeros(shape(dataSet))
    m = dataSet.shape[0]
    normDataSet = dataSet - tile(minVals, (m, 1))
    normDataSet = normDataSet / tile(ranges, (m, 1))
    return normDataSet, ranges, minVals


def datingClassTest():
    hoRatio = 0.50  
    datingDataMat, datingLabels = file2matrix(file_path)  
    normMat, ranges, minVals = autoNorm(datingDataMat)  
    m = normMat.shape[0]  
    numTestVecs = int(m * hoRatio)  
    errorCount = 0.0  

    for i in range(numTestVecs):  
        classifierResult = classify0(normMat[i, :], normMat[numTestVecs:m, :], datingLabels[numTestVecs:m], 3)  
        print(f"分类器预测结果: {classifierResult}, 真实标签: {datingLabels[i]}")  
        if (classifierResult != datingLabels[i]): 
            errorCount += 1.0
    
    print(f"总错误数: {errorCount}")  
    print(f"错误率: {errorCount / float(numTestVecs)}")  


def classify0(inX, dataSet, labels, k):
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
    result_list = ['不感兴趣', '有点兴趣', '非常有兴趣']
    while True:
        try:
            percent_tats = input("业余时间花费在视频游戏上的时间比率(输入q退出):")
            if percent_tats.lower() in ['q', 'exit']:
                return None
            percent_tats = float(percent_tats)
            ff_miles = float(input("每年飞行公里数："))
            ice_cream = float(input("每年消耗冰淇淋的升数："))
        except ValueError:
            print("输入必须是数字，请重新尝试。")
            continue
        datingDataMat, datingLabels = file2matrix(file_path)
        normMat, ranges, minVals = autoNorm(datingDataMat)

        in_arr = array([ff_miles, percent_tats, ice_cream])
        norm_in_arr = (in_arr - minVals) / ranges

        classifier_result = classify0(norm_in_arr, normMat, datingLabels, 3)
        idx = int(classifier_result) - 1
        desc = result_list[idx] if 0 <= idx < len(result_list) else str(classifier_result)
        print(f"你对这个人的印象是：{desc}\n")
        return True

if __name__ == "__main__":
    print("==== 约会数据 KNN 测试系统 ====")
    print("输入'q'或'exit'可以退出。")
    while True:
       
        flag = classify_person()  
        if flag is None:  
            print("程序已退出。")
            break

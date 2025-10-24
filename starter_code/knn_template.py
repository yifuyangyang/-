from numpy import *
import matplotlib.pyplot as plt
import operator

def createDataSet():
    group = array([[1.0, 1, 1], [1.0, 1.0], [0, 0], [0, 0.1]])
    labels = ["A", "A", "B", "B"]
    return group, labels

def file2matrix(filename):
    fr = open(filename)   # Open file
    array_olines = fr.readlines()  # Read all lines in the file
    number_lines = len(array_olines)  # Calculate number of lines
    return_mat = zeros((number_lines, 3))  # Initialize a matrix for data
    class_label_vector = []  # Initialize the list for labels
    index = 0
    for line in array_olines:
        line = line.strip()  # Remove newline characters
        list_from_line = line.split('\t')  # Split data by tab
        return_mat[index, :] = list_from_line[0:3]  # Assign feature data
        class_label_vector.append(int(list_from_line[-1]))  # Append label
        index += 1
    return return_mat, class_label_vector

file_path = r"C:\Users\Administrator\Desktop\lesson1\datingTestSet2.txt"
dating_data_mat, dating_labels = file2matrix(file_path)

plt.rcParams['font.sans-serif'] = ['SimHei']  # Use SimHei font for Chinese characters
plt.rcParams['axes.unicode_minus'] = False  # Solve the problem of minus sign display

fig = plt.figure()
# Create a subplot (1 row, 1 column, 1st plot)
ax = fig.add_subplot(111)

# Scatter plot
ax.scatter(dating_data_mat[:, 1], dating_data_mat[:, 2])
# Adjust point size and color by labels
ax.scatter(dating_data_mat[:, 1], dating_data_mat[:, 2], 15.0 * array(dating_labels), 15.0 * array(dating_labels))
ax.set_xlabel('Second Feature')
ax.set_ylabel('Third Feature')
ax.set_title('Feature Relationship Scatter Plot')
#plt.show()

def autoNorm(dataSet):
    """Normalize data"""
    minVals = dataSet.min(0)  # Minimum value for each column
    maxVals = dataSet.max(0)  # Maximum value for each column
    ranges = maxVals - minVals  # Range for each column
    normDataSet = zeros(shape(dataSet))  # Create a matrix with the same shape as dataSet
    m = dataSet.shape[0]  # Number of data points
    normDataSet = dataSet - tile(minVals, (m, 1))  # Subtract minimum value from each column
    normDataSet = normDataSet / tile(ranges, (m, 1))  # Normalize to [0,1]
    return normDataSet, ranges, minVals  # Return normalized dataset, range, and min values

def classify0(inX, dataSet, labels, k):
    """KNN Algorithm"""
    dataSetSize = dataSet.shape[0]  # Number of data points
    diffMat = tile(inX, (dataSetSize, 1)) - dataSet  # Subtract input from all points in dataset
    sqDiffMat = diffMat ** 2  # Square the differences
    sqDistances = sqDiffMat.sum(axis=1)  # Sum along each row (Euclidean distance squared)
    distances = sqDistances ** 0.5  # Take square root to get Euclidean distance
    sortedDistIndices = distances.argsort()  # Sort distances in ascending order
    classCount = {}  # Dictionary to count occurrences of each label
    for i in range(k):
        voteIlabel = labels[sortedDistIndices[i]]  # Get label of the closest point
        classCount[voteIlabel] = classCount.get(voteIlabel, 0) + 1  # Update count
    sortedClassCount = sorted(classCount.items(), key=operator.itemgetter(1), reverse=True)  # Sort by count
    return sortedClassCount[0][0]  # Return the label with the highest count

def datingClassTest():
    """Test the KNN classifier on the dating dataset"""
    hoRatio = 0.50  # 50% of the data is used for testing
    datingDataMat, datingLabels = file2matrix(file_path)  # Load dataset
    normMat, ranges, minVals = autoNorm(datingDataMat)  # Normalize dataset
    m = normMat.shape[0]  # Number of data points
    numTestVecs = int(m * hoRatio)  # Number of points to use for testing
    errorCount = 0.0  # Initialize error counter
    for i in range(numTestVecs):
        # Use the first numTestVecs points for testing
        classifierResult = classify0(normMat[i, :], normMat[numTestVecs:m, :], datingLabels[numTestVecs:m], 3)
        print(f"The classifier came back with: {classifierResult}, the real answer is: {datingLabels[i]}")
        if classifierResult != datingLabels[i]:  # If the result is incorrect, count it as an error
            errorCount += 1.0
    print(f"The total number of errors is: {errorCount}")
    print(f"The error rate is: {errorCount / float(numTestVecs)}")

def classify_person():
    """Interactive input for KNN classification"""
    resultList = ['Not at all', 'In small doses', 'In large doses']
    percentTats = float(input("Percentage of time spent playing video games?"))
    ffMiles = float(input("Frequent flier miles earned per year?"))
    iceCream = float(input("Liters of ice cream consumed per year?"))
    datingDataMat, datingLabels = file2matrix(file_path)
    normMat, ranges, minVals = autoNorm(datingDataMat)
    inArr = array([ffMiles, percentTats, iceCream])  # Convert user input into array
    classifierResult = classify0((inArr - minVals) / ranges, normMat, datingLabels, 3)  # Normalize input and classify
    print(f"You will probably like this person: {resultList[int(classifierResult) - 1]}")

# —— Main loop calling ——  
if __name__ == "__main__":
    datingClassTest()  # Run the test
    classify_person()  # Try the classification with user input

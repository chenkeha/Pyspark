from __future__ import print_function

import re
import sys
import numpy as np
from operator import add

from pyspark import SparkContext
numTopWords = 10000
def freqArray (listOfIndices):
	global numTopWords
	returnVal = np.zeros (numTopWords)
	for index in listOfIndices:
		returnVal[index] = returnVal[index] + 1
	mysum = np.sum (returnVal)
	returnVal = np.divide(returnVal, mysum)
	return returnVal

sc = SparkContext(appName="Assignment-4")

### Task 1
### Data Preparation
corpus = sc.textFile(sys.argv[1])
keyAndText = corpus.map(lambda x : (x[x.index('id="') + 4 : x.index('" url=')], x[x.index('">') + 2:][:-6]))
regex = re.compile('[^a-zA-Z]')

keyAndListOfWords = keyAndText.map(lambda x : (str(x[0]), regex.sub(' ', x[1]).lower().split()))

all_words=keyAndListOfWords.flatMap(lambda x: [(word,1) for word in x[1]])

all_words_counts=all_words.groupBy(lambda x: x[0]).map(lambda x: (x[0],len(x[1])))

top_n_words=all_words_counts.sortBy(lambda x:-x[1]).collect()[:numTopWords]

relative_freq_n=sc.parallelize(range(numTopWords))

dictionary=relative_freq_n.map(lambda x:(top_n_words[x][0],x))

### Task 2
### Build your learning model
allWordsWithDocID = keyAndListOfWords.flatMap(lambda x:((j, x[0]) for j in x[1]))

# Now join and link them, to get a set of ("word1", (dictionaryPos, docID)) pairs
allDictionaryWords = dictionary.join(allWordsWithDocID)

# Now, we drop the actual word itself to get a set of (docID, dictionaryPos) pairs
justDocAndPos = allDictionaryWords.map(lambda x: (x[1][1], x[1][0]))

# Now get a set of (docID, [dictionaryPos1, dictionaryPos2, dictionaryPos3...]) pairs
allDictionaryWordsInEachDoc = justDocAndPos.groupByKey()

# The following line this gets us a set of
# (docID,  [dictionaryPos1, dictionaryPos2, dictionaryPos3...]) pairs
allDocsAsNumpyArrays = allDictionaryWordsInEachDoc.map(
    lambda x: (1 if x[0].startswith('AU') else 0,
                np.concatenate((np.array([1]), freqArray(x[1])))))

weights = np.ones((numTopWords + 1, ))
alpha = 0.1
learning_rate = 0.001

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def h(x, weights):
    return sigmoid(np.sum(x * weights))

allDocsAsNumpyArrays.cache()
for epoch in range(50):
    temp = allDocsAsNumpyArrays.map(
        lambda sample: (sample[0], sample[1], h(sample[1], weights)))

    loss = temp.map(lambda sample: -(sample[0] * np.log(sample[2]) + (
        1 - sample[0]) * np.log(1 - sample[2]))).reduce(
            add) + alpha * np.sum(np.power(weights, 2))

    matrix = temp.map(lambda sample: (sample[0], 1 if sample[
        2] > 0.5 else 0)).map(lambda s: np.array([
            1 if s[0] == 1 and s[1] == 1 else 0,  # tp
            1 if s[0] == 0 and s[1] == 1 else 0,  # fp
            1 if s[0] == 1 and s[1] == 0 else 0,  # fn
            1 if s[0] == 0 and s[1] == 0 else 0
        ])).reduce(add)

    print(f'epoch:{epoch}, loss: {loss}, tp, fp, fn, tn: {matrix}')

    dw = temp.map(lambda sample: -(sample[0] - sample[2]) * sample[1]
                    ).reduce(add) / temp.count()
    weights -= alpha * weights
    weights -= learning_rate * dw

### Print the top 5 words with the highest coefficients
idx = weights[1:].argsort()[-5:]
print(
    f'top 5 words with highest coef: {dictionary.filter(lambda s: s[1] in idx).collect()}'
    )
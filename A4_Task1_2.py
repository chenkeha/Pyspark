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


if __name__ == "__main__":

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




	### Include the following results in your report:
	print("Index for 'applicant' is",dictionary.filter(lambda x: x[0]=='applicant').take(1)[0][1])
	print("Index for 'and' is",dictionary.filter(lambda x: x[0]=='and').take(1)[0][1])
	print("Index for 'attack' is",dictionary.filter(lambda x: x[0]=='attack').take(1)[0][1])
	print("Index for 'protein' is",dictionary.filter(lambda x: x[0]=='protein').take(1)[0][1])
	print("Index for 'car' is",dictionary.filter(lambda x: x[0]=='car').take(1)[0][1])
	print("Index for 'in' is",dictionary.filter(lambda x: x[0]=='in').take(1)[0][1])




	### Task 2
	### Build your learning model

	# First, try to get the data into the format of [doc_id, list_of_word_index_on_dictionary], 
	# then turn the second element into a frequency array by using freqArray() function
	word_docID=keyAndListOfWords.flatMap(lambda x: ((k, x[0]) for k in x[1]))
	word_dictIndex_docID=dictionary.join(word_docID)
	docID_dictIndex_pair=word_dictIndex_docID.map(lambda x: (x[1][1],x[1][0]))
	docID_dictIndexList=docID_dictIndex_pair.groupByKey()

	#get the frequency array with corresponding label for each document, add a constant term for the frequency array
	freqArray_label=docID_dictIndexList.map(lambda x: (np.concatenate((np.array([1]),freqArray(x[1]))), 1 if x[0].startswith("AU") else 0))
	freqArray_label.cache()

	weights=np.ones((numTopWords+1,))
	alpha=0.1
	learning_rate=0.001
	
	def hf(x, weights):
		return 1/(1+np.exp(-np.sum(weights*x)))
	
	def hf_entropy(input_label_hf):
		return -(input_label_hf[1]*np.log(input_label_hf[2])+(1-input_label_hf[1])*np.log(1-input_label_hf[2]))


	for iteration in range(50):
		input_label_hf=freqArray_label.map(lambda x: (x[0], x[1], hf(x[0],weights)))
		loss=input_label_hf.map(hf_entropy).reduce(add)+alpha*np.sum(np.power(weights,2))
		index_top5=weights[1:].argsort()[-5:]
		top5_words=dictionary.filter(lambda x: x[1] in index_top5).collect()
		print("Iteration:",iteration+1,"loss=",loss,"top 5 words with highest coefficients:",top5_words)
		dw = (1/input_label_hf.count())*input_label_hf.map(lambda x: (x[2] - x[1]) * x[0]).reduce(add)
		weights -= alpha * weights
		weights -= learning_rate * dw

	### Print the top 5 words with the highest coefficients
	print("The top 5 words with highest coefficients in the end are:",top5_words)
	

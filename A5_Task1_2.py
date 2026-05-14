from __future__ import print_function

import re
import sys
import numpy as np
from pyspark import SparkContext
from pyspark.sql import SparkSession
import time
from pyspark.ml.feature import StopWordsRemover, Tokenizer, CountVectorizer, IDF, PCA
from pyspark.ml.classification import LogisticRegression, LinearSVC
from pyspark.ml.evaluation import MulticlassClassificationEvaluator


sc = SparkContext.getOrCreate()
spark = SparkSession.builder.getOrCreate()

# If needed, use this helper function
# You can implement your own version if you find it more appropriate 

if __name__ == "__main__":

	# Use this code to read the data
    ##TRAIN
    # Use this code to reade the data
    corpus = sc.textFile(sys.argv[1], 1)
    keyAndText = corpus.map(lambda x : (x[x.index('id="') + 4 : x.index('" url=')], x[x.index('">') + 2:][:-6])).map(lambda x: (x[0], int(x[0].startswith("AU")),x[1]))   
    # Spark DataFrame to be used wiht MLlib 
    df = spark.createDataFrame(keyAndText).toDF("id","label","text").cache()

    #Task 1 - Vectorize the Data
    start_time_vec=time.time()

    tokenizer = Tokenizer(inputCol="text", outputCol="words")
    df = tokenizer.transform(df)
    stopwords = StopWordsRemover.loadDefaultStopWords("english")
    remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")
    filtered_data = remover.transform(df)
    cv=CountVectorizer(inputCol="filtered_words", outputCol="features", vocabSize=5000)
    cv_model=cv.fit(filtered_data)
    vec_data=cv_model.transform(filtered_data)

    finish_time_vec=time.time()

    ##Task 1 Subtask 1 - Print the first 10 words of the vocabulary
    vocab=cv_model.vocabulary[:10]
    print("The first 10 words of the vocabulary are:", [word for word in vocab])

    ##Task 1 Subtask 2 - Print the total time needed for vectorization process
    vec_time=finish_time_vec-start_time_vec
    print("The total time needed for the vectorization process is:",vec_time)

    ##Cache the dataframe to be used in later tasks
    idf=IDF(inputCol="features",outputCol="features_idf")
    idf_model=idf.fit(vec_data)
    df_final=idf_model.transform(vec_data)    
    df_final.cache()

    ##TEST
    #Use this code to read the data
    corpust = sc.textFile(sys.argv[2], 1)
    keyAndTextt = corpust.map(lambda x : (x[x.index('id="') + 4 : x.index('" url=')], x[x.index('">') + 2:][:-6])).map(lambda x: (x[0], int(x[0].startswith("AU")),x[1]))   
    # Spark DataFrame to be used wiht MLlib 
    test = spark.createDataFrame(keyAndTextt).toDF("id","label","text").cache()

    tk=Tokenizer(inputCol="text", outputCol="words")
    test=tk.transform(test)
    stopwords = StopWordsRemover.loadDefaultStopWords("english")
    remover=StopWordsRemover(inputCol="words", outputCol="filtered_words")
    test=remover.transform(test)
    vec_data_test=cv_model.transform(test)
    test_final=idf_model.transform(vec_data_test)



    
    ### Task 2
    ### Build your learning model using Logistic Regression
    start_time_logit=time.time()

    log_reg=LogisticRegression(maxIter=20)
    log_reg_model=log_reg.fit(df_final)
    end_time_logit_train=time.time()

    pred=log_reg_model.transform(test_final)
    end_time_logit_test=time.time()

    eval=MulticlassClassificationEvaluator(metricName="f1")
    precision=eval.evaluate(pred,{eval.metricName:"weightedPrecision"})
    recall=eval.evaluate(pred,{eval.metricName:"weightedRecall"})
    f1=eval.evaluate(pred)
    confusionMatrix=pred.groupBy("label", "prediction").count()
    end_time_logit_eval=time.time()

    end_time_logit=time.time()

    total_time_logit_train=end_time_logit_train-start_time_logit
    total_time_logit_test=end_time_logit_test-end_time_logit_train
    total_time_logit_eval=end_time_logit_eval-end_time_logit_test
    total_time_logit=end_time_logit-start_time_logit

    print("\nPerformance Metrics: Logisitic Regression")
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)
    print("Confusion Matrix:", confusionMatrix)
    print('The total time needed to train the model: {} secs\nEvaluate the model: {} secs\nTest the model: {} secs\nTotal Time: {} secs'.format(total_time_logit_train,total_time_logit_eval,total_time_logit_test,total_time_logit))
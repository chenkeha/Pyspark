from __future__ import print_function

import os
import sys
import requests
from operator import add

from pyspark import SparkConf,SparkContext
from pyspark.streaming import StreamingContext

from pyspark.sql import SparkSession
from pyspark.sql import SQLContext

from pyspark.sql.types import *
from pyspark.sql import functions as func
from pyspark.sql.functions import *
import numpy as np


#Exception Handling and removing wrong datalines
def isfloat(value):
    try:
        float(value)
        return True
 
    except:
         return False

#Function - Cleaning
#For example, remove lines if they don’t have 16 values and 
# checking if the trip distance and fare amount is a float number
# checking if the trip duration is more than a minute, trip distance is more than 0.1 miles, 
# fare amount and total amount are more than 0.1 dollars
def correctRows(p):
    if(len(p)==17):
        if(isfloat(p[5]) and isfloat(p[11])):
            if(float(p[4])> 60 and float(p[5])>0 and float(p[11])> 0 and float(p[16])> 0):
                return p

def correctAmount(p):
    if (float(p[11])>=1 and float(p[11])<=600):
        return p
#Main
if __name__ == "__main__":
    # if len(sys.argv) != 4:
    #     print("Usage: main_task1 <file> <output> ", file=sys.stderr)
    #     exit(-1)
    
    sc = SparkContext(appName="Assignment-3")
    
    rdd = sc.textFile(sys.argv[1])

    rdd=rdd.map(lambda row: row.split(",")).filter(correctRows).filter(correctAmount)

    data = rdd.map(lambda row: ([float(row[4]), float(row[5]), float(row[11]), float(row[15])], float(row[16])))
    data.cache()

    N=data.count()

    m_mlr = np.zeros(4)
    b_mlr = 0
    learning_rate_mlr = 0.00000001
    iterations_mlr= 50
    previous_cost = float('inf')

    bold_increase_factor= 1.05
    bold_decrease_factor = 0.5
    for iteration in range(iterations_mlr):
        dm = (2/N)*data.map(lambda x: -np.array(x[0])*(x[1] - (np.dot(m_mlr, x[0]) + b_mlr))).reduce(add)
        db = (2/N)*data.map(lambda x: -(x[1] - (np.dot(m_mlr, x[0]) + b_mlr))).reduce(add)

        m_mlr=m_mlr-learning_rate_mlr*dm
        b_mlr=b_mlr-learning_rate_mlr*db

        cost_mlr = data.map(lambda x: (x[1] - (np.dot(m_mlr, x[0]) + b_mlr)) ** 2).reduce(add)

        if cost_mlr<previous_cost:
            learning_rate_mlr*=bold_increase_factor
        else:
            learning_rate_mlr*=bold_decrease_factor
        previous_cost=cost_mlr

        print(f'Iteration {iteration+1}: m = {m_mlr}, b = {b_mlr}, learning_rate = {learning_rate_mlr}, cost = {cost_mlr}')
    
    
    # print the cost, intercept, the slopes (m1,m2,m3,m4), and learning rate for each iteration

    # Results_3 should have b, m1, m2, m3, and m4 parameters from the gradient Descent Calculations
    results_3=sc.parallelize([(b_mlr, m_mlr[0],m_mlr[1],m_mlr[2],m_mlr[3])])
    results_3.coalesce(1).saveAsTextFile(sys.argv[2])
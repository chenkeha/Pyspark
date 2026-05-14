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
# checking if the trip duration is more than a minute, trip distance is more than 0 miles, 
# fare amount and total amount are more than 0 dollars
def correctRows(p):
    if(len(p)==17):
        if(isfloat(p[5]) and isfloat(p[11])):
            if(float(p[4])> 60 and float(p[5])>0 and float(p[11])> 0 and float(p[16])> 0):
                return p

def taxi_driver_tp(df):
    line = df.split(",")
    if len(line[0]) == 32 and len(line[1]) == 32 and correctRows(line) is not None:
        return line[0], line[1]


def taxi_count_tp(td_tp):
    taxi_id = td_tp[0]
    count = 0
    counted_d=[]
    for d in td_tp[1]:
        if d not in counted_d:
            count += 1
            counted_d.append(d)
    return taxi_id, count


def driver_time_money(df):
    line = df.split(",")
    if len(line[0]) == 32 and len(line[1]) == 32 and correctRows(line) is not None:
        return line[1], (float(line[4]), float(line[16]))


def driver_amount_tp(sa_tp):
    sec = 0
    amount = 0
    for i in sa_tp[1]:
        sec += i[0]
        amount += i[1]

    return sa_tp[0], amount / (sec / 60)

#Main
if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: main_task1 <file> <output> ", file=sys.stderr)
        exit(-1)
    
    sc = SparkContext(appName="Assignment-1")
    
    rdd = sc.textFile(sys.argv[1])

    #Task 1
    results_1 = rdd.map(taxi_driver_tp).filter(lambda x: x is not None).groupByKey().map(taxi_count_tp).filter(lambda x: x is not None).sortBy(lambda x: x[1], ascending=False).take(num=10)
    results_1 = sc.parallelize(results_1)
    results_1.coalesce(1).saveAsTextFile(sys.argv[2])


    #Task 2
    results_2 = rdd.map(driver_time_money).filter(lambda x: x is not None).groupByKey().map(driver_amount_tp).filter(lambda x: x is not None).sortBy(lambda x: x[1], ascending=False).take(num=10)
    results_2 = sc.parallelize(results_2)
    results_2.coalesce(1).saveAsTextFile(sys.argv[3])


    #Task 3 - Optional 
    #Your code goes here

    #Task 4 - Optional 
    #Your code goes here


    sc.stop()
from pyspark import SparkContext
from pyspark.sql import SparkSession
import pandas as pd
import sys

sc=SparkContext("local")
spark = SparkSession.builder.getOrCreate()
df = spark.read.csv(sys.argv[1])
category_count_df = df.groupBy('_c1').count().toPandas()
summary_stats=category_count_df.describe()
top_10_categories=category_count_df.sort_values('count', ascending=False).head(10)
print("Summary Statistics:")
print(summary_stats)
print("Top 10 Most Used Wikipedia Categories:")
print(top_10_categories)
sc.stop()
spark.stop()
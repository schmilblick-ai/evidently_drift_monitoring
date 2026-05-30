# import libraries
import json
import pandas as pd
import numpy as np
from sklearn import datasets #💀 datasets.fetch_openml - openml academic project is dead
from ucimlrepo import fetch_ucirepo, dotdict 

#from evidently import Report

from evidently import Dataset
from evidently import Report
from evidently import DataDefinition
#from evidently.legacy.metrics.data_drift.data_drift_table import DataDriftTable
#from evidently.legacy.metrics.data_drift.dataset_drift_metric import DatasetDriftMetric

from evidently.presets.drift import DataDriftPreset
from evidently.metrics import DriftedColumnsCount, ValueDrift
from evidently.ui.workspace import Workspace, Project, Snapshot


# We create a workspace to interact with the ui and define space saving - can be multiples ...
# You open the ui to browse various workspaces :: evidently ui --workspace "myotherpath
ws:Workspace = Workspace("./workspace")


# Fetch the dataset
#adult_data = datasets.fetch_openml(name='adult', version=2, as_frame='auto')
# Transform into dataframe
#adult = adult_data.frame

#TOWARD EVIDENTLY TODAY
#  update the new material and find the API doc hidden in the place https://docs.evidentlyai.com/docs/library/data_definition

#RECOVER THE DATA LOST ON openML and old days - this academic project no longer feal relevant.
#UCIrvin Gateway (or load your data local for demo is best)
def open_misery_get_data():
    #here is the full story, but we can go one liner
    #browse uci datasets and give them a cofee
    #https://archive.ics.uci.edu/dataset
    #https://archive.ics.uci.edu/dataset/2/adult
    #you get the id
    # fetch dataset 
    # https://github.com/uci-ml-repo/ucimlrepo

    adult_uci:dotdict  = fetch_ucirepo(id=2) 
    #bike_sharing:dotdict = fetch_ucirepo(id=275) 

    # data (as pandas dataframes) 
    X = adult_uci.data.features 
    y = adult_uci.data.targets 
    
    print(adult_uci)
    # metadata 
    print(adult_uci.metadata) 
    
    # variable information 
    print(adult_uci.variables) 

    #PANDAS Gateway (So back on our legs on pandas)
    adult=adult_uci.data.original
    print(adult.info(),adult.head())
    return adult

# one liner get data - we should save locally


adult = fetch_ucirepo(id=2).data.original

# Split the dataset for drift detection into reference and current data
adult_ref = adult[~adult.education.isin(['Some-college', 'HS-grad', 'Bachelors'])]
adult_cur = adult[adult.education.isin(['Some-college', 'HS-grad', 'Bachelors'])]
# Introduce missing values for demonstration
adult_cur.iloc[:2000, 3:5] = np.nan


#EVIDENTLY GATEWAY - enter evidently realm
eval_adult_ref = Dataset.from_pandas(adult_ref, data_definition=DataDefinition())

#adding DESCRIPTORS ? https://docs.evidentlyai.com/docs/library/descriptors
# Each descriptor computes a score or label per row of your dataset. You can combine multiple descriptors and set optional pass/fail conditions. You can use built-in descriptors or create custom ones using LLM prompts or Python


# Initialize the report with desired metrics
data_drift_dataset_report:Report = Report(metrics=[
      DataDriftPreset(drift_share=0.7, method="psi")
    , DataDriftPreset(cat_method="psi", cat_threshold="0.3")
    , ValueDrift(column="income", method="psi")])

# Run the report
my_first_snap : Snapshot = data_drift_dataset_report.run(reference_data=adult_ref, current_data=adult_cur)

#open the UI simply empty - 
#evidently ui
#get used to it, add a projet manually


#adding in the UI
myFirstProjet:Project = ws.list_projects()[0]
ws.add_run(myFirstProjet.id, my_first_snap, include_data=False)


#old fashion way json export
# Convert the JSON string to a Python dictionary for pretty printing

# Save the report in JSON format with indentation for better readability
with open('data_drift_report.json', 'w') as f:
    json.dump(my_first_snap.json(), f, indent=4)

# save HTML
my_first_snap.save_html("Data drift report.html")


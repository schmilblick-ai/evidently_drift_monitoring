#configured for evidently 0.7.21
import evidently
import datetime
import pandas as pd
import numpy as np
import requests
import zipfile
import io
import json
from sklearn import datasets, ensemble, model_selection
from scipy.stats import anderson_ksamp
# ref https://github.com/search?q=repo%3Aevidentlyai%2Fevidently+RegressionQualityMetric&type=code
# ref https://github.com/search?q=repo%3Aevidentlyai%2Fevidently+ColumnMapping&type=code
# from evidently.pipeline.column_mapping import ColumnMapping 💀 is legacy only will go with Dataset data wrapper for 0.7.21
from evidently import Report, DataDefinition, Dataset, Regression
from evidently.presets import RegressionPreset, DataDriftPreset
from evidently.legacy.metric_preset import TargetDriftPreset
from evidently.metrics.regression import RegressionQualityMetric, RegressionErrorPlot, RegressionErrorDistribution
from evidently.metrics import ValueDrift
from evidently.ui.workspace import Workspace, Project, Snapshot
from evidently.legacy.pipeline.column_mapping import ColumnMapping
# from evidently.metrics.regression import (
#     RegressionPredictedVsActualPlot,    # scatter target vs prediction
#      RegressionErrorDistribution,        # distribution des erreurs
#     RegressionErrorPlot,                # erreurs dans le temps
#     RegressionErrorNormality,           # QQ-plot normalité des erreurs
# )-> 
from evidently.presets import RegressionQuality
from evidently.metrics import ValueDrift, MAE, RMSE, R2Score, MeanError
from evidently.metrics import GroupBy

# ignore warnings
import warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')


# Gateway pour l'ingestion de données
# custom functions
def _fetch_data() -> pd.DataFrame:
    content = requests.get("https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip", verify=False).content
    with zipfile.ZipFile(io.BytesIO(content)) as arc:
        raw_data = pd.read_csv(arc.open("hour.csv"), header=0, sep=',', parse_dates=['dteday']) 
    return raw_data

def _process_data(raw_data: pd.DataFrame) -> pd.DataFrame:
    raw_data.index = raw_data.apply(lambda row: datetime.datetime.combine(row.dteday.date(), datetime.time(row.hr)), axis=1)
    return raw_data


# Gateway pour l'entrainement du modèle
def get_subset(raw_data: pd.DataFrame,period):
    # Reference and current data split
    return raw_data.loc[period[0]:period[1]]


# Modeling Gateway 
def generate_RFRegressor_snapshot(reference_data) -> tuple[ensemble.RandomForestRegressor,Snapshot]:
    # Train test split ONLY on reference_jan11
    X_train, X_test, y_train, y_test = model_selection.train_test_split(
        reference_data[numerical_features + categorical_features],
        reference_data[target], #cnt
        test_size=0.3
    )

    # Model training
    regressor = ensemble.RandomForestRegressor(random_state = 0, n_estimators = 50)
    regressor.fit(X_train, y_train)
    
    # Predictions
    preds_train = regressor.predict(X_train)
    preds_test  = regressor.predict(X_test)

    # Gateway validation du modèle
    #-----------------------------
    # Add actual target and prediction columns to the training data for later performance analysis
    X_train['target']     = y_train
    X_train['prediction'] = preds_train

    # Add actual target and prediction columns to the test data for later performance analysis
    X_test['target']      = y_test
    X_test['prediction']  = preds_test
    
    # Initialize the column mapping object which evidently uses to know how the data is structured
    #column_mapping = ColumnMapping()
    
    # Map the actual target and prediction column names in the dataset for evidently
    #column_mapping.target = 'target'
    #column_mapping.prediction = 'prediction'
    # Specify which features are numerical and which are categorical for the evidently report
    #column_mapping.numerical_features = numerical_features
    #column_mapping.categorical_features = categorical_features
    # Initialize the regression performance report with the default regression metrics preset

    # en version 0.7.21 la plus récente, exit le ColumnMapping() qui est legacy
    #rédaction du wrapper data_definition à aller chercher
    data_definition = DataDefinition(regression=[Regression(
        target='target',         
        prediction='prediction', 
        )]
      ,numerical_columns=numerical_features
      ,categorical_columns=categorical_features
    )  

    #application du wrapper le Train est la référence et le test le current
    reference_dataset = Dataset.from_pandas(X_train.sort_index(), data_definition=data_definition )
    current_dataset   = Dataset.from_pandas(X_test.sort_index(), data_definition=data_definition )
  
    regression_performance_report = Report(metrics=[RegressionPreset(),])

    # Run the regression performance report using the training data as reference and test data as current
    # The data is sorted by index to ensure consistent ordering for the comparison - Column Mapping is on Dataset Wrapper
    aSnap = regression_performance_report.run(reference_data=reference_dataset, current_data=current_dataset, name="STEP 2.®️ Validation du modèle")
    return regressor, aSnap

def Script1_DriftAnalysis(regressor, reference_jan11) -> tuple[ensemble.RandomForestRegressor, pd.DataFrame, Snapshot]:
    
    # Train the production model sur les data de janvier dispo au début
    regressor.fit(reference_jan11[numerical_features + categorical_features], reference_jan11[target])
    
    # Perform column mapping
    # en version 0.7.21 la plus récente, exit le ColumnMapping() qui est legacy
    #rédaction du wrapper data_definition à aller chercher

    data_definition = DataDefinition(regression=[Regression(
          target    = target
        , prediction= prediction
        )]
      ,numerical_columns=numerical_features
      ,categorical_columns=categorical_features
    )  
 
    # Generate predictions for the reference data
    reference_jan11[prediction] = regressor.predict(reference_jan11[numerical_features + categorical_features])

    #translation into evidenlty wrapper
    reference_jan11_dataset = Dataset.from_pandas(reference_jan11.sort_index(), data_definition=data_definition )

    # Initialize the regression performance report with the default regression metrics preset
    regression_performance_report = Report(metrics=[RegressionPreset()])

    # Run the regression performance report using the reference dataset wrapped
    myTrainSnap = regression_performance_report.run(current_data=reference_jan11_dataset, name="STEP 3. 🚀 modèle de production sur l'ensemble des données de janvier")
    return regressor, reference_jan11, myTrainSnap

# curr current_feb11.loc['2011-02-14 00:00:00':'2011-02-21 23:00:00']
# a faire boucler sur les 3 weeks
def Script2_WeeklyDrift(regressor, reference_jan11,current_week, id) -> tuple[Snapshot,Snapshot,Snapshot]:
    # en version 0.7.21 la plus récente, exit le ColumnMapping() qui est legacy
    #rédaction du wrapper data_definition à aller chercher
    data_definition = DataDefinition(regression=[Regression(
        target=target,        # <- nom réel de la colonne target du namespace global
        prediction=prediction, # <- nom réel de la colonne prediction depuis le namespace global
        )]
      ,categorical_columns=[]
      ,numerical_columns=numerical_features+[target,prediction]
    ) 

    # Generate predictions for the current_week data
    current_week[prediction] = regressor.predict(current_week[numerical_features + categorical_features])

    #application du wrapper - reference_jan11 transmis avec les prédictions initiales
    reference_dataset = Dataset.from_pandas(reference_jan11, data_definition=data_definition )
    current_weekset   = Dataset.from_pandas(current_week, data_definition=data_definition )


    #définition du template data_drift_report
    regre_perf_report  :Report = Report(metrics=[RegressionPreset()])
    data_drift_report  :Report = Report(metrics=[DataDriftPreset()])
    #we use the population stability index for this count / ou wasserstein
    #, method="wasserstein", threshold=0.1
    # référence https://docs.evidentlyai.com/metrics/customize_data_drift
    targetdrift_report :Report = Report(metrics=[
         ValueDrift(column=target, method="wasserstein", threshold=0.1)
       , ValueDrift(column=target, method="psi", threshold=0.1)  
       , ValueDrift(column=prediction,method="wasserstein", threshold=0.1)
       #, RegressionPredictedVsActualPlot()  # !! target vs prediction sur même graphe
       #, RegressionErrorDistribution()      #    distribution de (target - prediction)
       #, RegressionErrorPlot() 
       # ->
       , RegressionQuality(
            pred_actual_plot=True,  # scatter target vs prediction
            error_plot=True,        # erreurs dans le temps
            error_distr=True        # distribution des résidus
        )
       ])
    #comme TargetDriftPreset était juste une sorte de data projection -> no more Report(metrics=[TargetDriftPreset()])        

    #construction du snapshot
    regr_perf_snap  = regre_perf_report.run(reference_data=reference_dataset, current_data=current_weekset,name=f" Step 4. 📆📈 Weekly regression perf {id}" )
    data_drift_snap = data_drift_report.run(reference_data=reference_dataset, current_data=current_weekset,name=f" Step 5. 📆📊 Weekly data drift {id}" )
    tgt_drift_snap = targetdrift_report.run(reference_data=reference_dataset, current_data=current_weekset,name=f" Step 6. 📆🎯 Weekly target drift {id}" )

    #pret pour la Gateway de sauvegarde dans l'espace de travail workspace
    return regr_perf_snap, data_drift_snap, tgt_drift_snap

def alloc_project(workspace :Workspace, project_name, project_description) -> Project:
    """
    Adds a report to an existing or new project in a workspace.
    This function will be useful to you
    """
    # Check if project already exists
    project = None
    for p in workspace.list_projects():
        if p.name == project_name:
            project:Project = p
            break
    
    # Create a new project if it doesn't exist
    if project is None:
        project:Project = workspace.create_project(project_name)
        project.description = project_description
        print(f"New project {project_name} allocated")
        return project
    
    print(f"Existing project {project_name} reallocated")
    return project


if __name__ == "__main__":
    # Defining workspace and project details
    WORKSPACE_NAME = "workspace"
    PROJECT_NAME = "randomForestRegressor"
    PROJECT_DESC = "Evidently random Forest exam Dashboards"

    # Feature definition PEP8 naming convention respected
    global target, prediction, numerical_features, categorical_features
    target = 'cnt'
    prediction = 'prediction'
    numerical_features  = ['temp', 'atemp', 'hum', 'windspeed', 'mnth', 'hr', 'weekday']
    categorical_features = ['season', 'holiday', 'workingday']

    # load data
    raw_data = _process_data(_fetch_data())

    # periods definition
    calendar = { 
       "jan11"  : ['2011-01-01 00:00:00' , '2011-01-28 23:00:00'] 
     , "feb11"  : ['2011-01-29 00:00:00' , '2011-02-28 23:00:00']          
     , "week 1" : ['2011-01-29 00:00:00' , '2011-02-07 23:59:59']
     , "week 2" : ['2011-02-07 00:00:00' , '2011-02-14 23:59:59']
     , "week 3" : ['2011-02-15 00:00:00' , '2011-02-21 23:59:59']
    }

    # Set workspace
    workspace = Workspace(WORKSPACE_NAME)
    project = alloc_project(workspace,PROJECT_NAME, PROJECT_DESC)


    # Prepare reference and current datasets
    reference_jan11 = get_subset(raw_data,calendar["jan11"])
    #reference_feb11 = get_subset(raw_data,calendar["feb11"])

    #(1)  un premier fit/predict de test sur données dispo en janvier - 70/30 %
    myregressor_jan11_70, mysnap_jan11_70 = generate_RFRegressor_snapshot(reference_jan11)
    # Add report to workspace
    workspace.add_run(project.id, mysnap_jan11_70, include_data=False)

    #(2) un fit/predict sur toutes les données dispo de janvier - 100 %
    myregressor_jan11, reference_jan11_p, mysnap_jan11= Script1_DriftAnalysis(myregressor_jan11_70, reference_jan11)
    workspace.add_run(project.id, mysnap_jan11, include_data=False)
    
    #normaly saved to disk, rendu persistant pour les semaines à venir - regressor and reference_jan11_p enrichi de "prediction"

    #(3)(4)(5) les prédicts sur les semaines à venir et simulaton de la collection au file du temps
    for k in range(3):
       #ici on boucle , mais ce process est une routine à part en principe
       current_week_data = get_subset(raw_data,calendar[f"week {k+1}"]) 
       id= f"WEEK {k+1} -> " + " :: ".join(calendar[f"week {k+1}"]) 
       regr_perf_snap, data_drift_snap, tgt_drift_snap=Script2_WeeklyDrift(myregressor_jan11, reference_jan11_p, current_week_data, id=id)
       workspace.add_run(project.id, regr_perf_snap, include_data=False)
       workspace.add_run(project.id, data_drift_snap, include_data=False)
       workspace.add_run(project.id, tgt_drift_snap, include_data=False)


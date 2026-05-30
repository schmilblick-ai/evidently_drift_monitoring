import numpy as np
import pandas as pd
from sklearn import datasets
from evidently import Report, DataDefinition, Dataset, Regression
from evidently.presets import RegressionPreset
from evidently.ui.workspace import Workspace, Project, Snapshot

def get_data():
    """
    Loads the diabetes dataset from sklearn and creates a DataFrame.
    """
    diabetes_data = datasets.load_diabetes()
    diabetes_df = pd.DataFrame(diabetes_data.data, columns=diabetes_data.feature_names)
    diabetes_df['target'] = diabetes_data.target
    
    # here we simulate a prediction
    diabetes_df['prediction'] = diabetes_df['target'].values + np.random.normal(0, 3, diabetes_df.shape[0])
    return diabetes_df

def prepare_data(dataframe, ref_sample_size, curr_sample_size):
    """
    Prepares reference and current datasets for comparison.
    """
    reference_data = dataframe.sample(n=ref_sample_size, replace=False)
    current_data = dataframe.sample(n=curr_sample_size, replace=False)
    return reference_data, current_data

def generate_regression_performance_report(reference_data, current_data) -> Snapshot:
    """
    Generates a regression performance report using Evidently.
    """
    # Create a report instance for regression with RegressionPreset()
    regression_performance_report:Report = Report(metrics=[RegressionPreset()],)

    #rédaction du wrapper data_def à aller chercher
    data_definition = DataDefinition(regression=[Regression(
        target="target",        # <- nom réel de la colonne target
        prediction="prediction" # <- nom réel de la colonne prediction
    )])    

    reference_dataset = Dataset.from_pandas(reference_data.sort_index(), data_definition=data_definition )
    current_dataset = Dataset.from_pandas( current_data.sort_index(), data_definition=data_definition )

    # Run the report
    mySnappingFingers:Snapshot = regression_performance_report.run(reference_data=reference_dataset , current_data=current_dataset )
    return mySnappingFingers

def add_report_to_workspace(workspace, project_name, project_description, snapshot):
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

    # Add a snapshot to the project
    workspace.add_run(project.id, snapshot, include_data=False)
    print(f"New report added to project {project_name}")


if __name__ == "__main__":
    WORKSPACE_NAME = "workspace"
    PROJECT_NAME = "regression_monitoring"
    PROJECT_DESCRIPTION = "Evidently Dashboards"

# Get the diabetes dataset
    diabetes_df = get_data()

# Prepare reference and current datasets by taking a sample of 50 rows
    reference_data, current_data = prepare_data(diabetes_df, ref_sample_size=50, curr_sample_size=50)

# Generate the regression performance report
    regression_snapshot:Snapshot = generate_regression_performance_report(reference_data, current_data)

# Create and Add report to workspace
    workspace = Workspace.create(WORKSPACE_NAME)
    add_report_to_workspace(workspace, PROJECT_NAME, PROJECT_DESCRIPTION, regression_snapshot)

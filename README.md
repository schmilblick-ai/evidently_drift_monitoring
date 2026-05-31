# [Evidently](https://www.evidentlyai.com/)  - Evidemment

![Evidently](https://cdn.prod.website-files.com/660ef16a9e0687d9cc2746d7/66180fbf4f40e9ed73ca2d39_evidently_ai_logo_fi.png)

<details><summary>Evidently nous aide à charter du drift monitoring. Quiconque en à déjà implémenté connait un peu l'aspet fastidieux de la ...</summary> démarche de production pour l'analyse des glissement silencieux de nos données, des comparaisons et des projections graphiques pour faire paraitre les changements subtiles des distributions. La toolbox evidently est pratique, concise et esthétique. Pour ceux qui prendrait le train en marche ici, vous êtes a deux pas de programmes assez structurant et de représentations graphiques efficace. Sans vouloir prétendre à me substituer aux autres productions certainement nombreuses sur cet outil, je partage ici les quelques questions qui me sont venu à l'usage. 
</details>

## 1. Cette exploration sur evidently permet d'apporter les réponses aux questions suivantes :

### Notre modèle prétexte porte sur la location de vélos
<details>
<Summary> Sur la base de notre modélisation avec une **RandomForestRegression** pour l'estimation de la quantité de vélo à louer, en fonction des horaires et événement météo, nous décidons ...
</summary> aussi de mettre en place un suivi de modèle afin de pouvoir planifier et séparer entrainement et usage des prédictions.
Suite à notre préparation du script numéro 5_ illustré dans ce repos github, nous voyons la structuration d'une première réponse exploratoire sur la mise en oeuvre d'évidently.

Quatre phases MLOps cycliques sont à considérer, Une phase exploratoire, Une phase mise en prodution, et une phase de prédiction, un phase de surveillance et de décision par rapport au servicing de notre modèle.

Dans la phase exploratoires, la détermination au travers de plusieurs modèles, sur un premier jeux de données, du modèle naviguant optimal, répondant le mieux à la problématique et aux données dispo à date. Un traditionnelle split 70/30 pour modéliser et évaluer sera utilisé.

Une fois le modèle et ses hyperparametres déterminé, Pour une production efficace, nous aurons un script qui fait un train et predict et snapshot evidently dans un Rapport evidently adpaté, sur une période fournit en parametre, pour 100% des données disponibles au démarrage et dont un snapshot nous donnera un benchmark pour les prédictions à venir.

Evidently nous accompagnera dans notre troisième phase de production régulière de prédiction et de snapshopt d'observabilité.

A nous d'organiser des revues régulière de suivit ou de se laisser soliciter par des allertes en cas de drift, de dérive dans nos données ou nos métriques consciencieusement choisi au départ. De nombreuses configuration sont possible, tant sur des séries numériques que sur des données catégorielles ou multicatégorielles.

Et de guider les Ops pour réentrainement et feedbacks.

Ici dans notre mise en oeuvre, nous avons chainé les quatres approches dans une seule simulation, mais le découpage de ce traitement serait à considérer dans un usage de production.
</details>

### Un petit script et une ligne de commande au terminal - *swiss army knife mode*
<details>
<summary>
Donc : un petit script [5_randomforestRegressor.py](5_randomforestRegressor.py) et un one liner:<br>
``` . .venv/bin/activate && python 5_randomforestRegressor.py && evidently ui ```

(projet python gérer avec [uv](https://docs.astral.sh/uv/reference/cli/))

...</summary>
Bon alors oui
vous forkez le repo sur un dossier chez vous - pouvez configurer votre propre dossier github aussi
une fois sur votre dossier les prompts LLM un peu structurant la démarche
- aide moi à installer l'installeur python rapide [uv](https://docs.astral.sh/uv/reference/cli/) de chez [astral.sh](https://astral.sh/)
- install des dépendances du projet ```uv sync```
- run le one liner suivant <br>``` . .venv/bin/activate && python 5_randomforestRegressor.py && evidently ui ```


</details>


## Après l'étape 4, expliquons ce qui a changé au cours des semaines 1, 2 et 3.
Nous sommes en hiver, en semaine de février on observe du drift autour de la météo
les variables mth, hum, temp, atemp, windspeed (v), voit le mode de leur distribution évoluer

Mais en première lecture on voit une dégradation de l'erreur standard de nos prédiction de nombre de bike en circulation, de 14 à 15 les deux premières semaine, à 25 (erreur sur le comptage estimé) 

## Après l'étape 5, expliquez ce qui semble être la cause première de la dérive (uniquement à l'aide de données).

ce qu'on voir dans les différents diagrammes, notamment *Predicted vs Actual in Time*, 
c'est une baisse significatives des volumens et un écrat entre prédicion qui intervient en troisième semaine de février.

l'erreur prédite s'accroit à partir du 6 février

On devine l'influence sur le traffique de la période scolaire.

On le voit également à partir de ma 3ème semaine, le R2 qui se dégrade

Nos diagramme de drift font rejoindre cnt au lots des variables météorologique, on passe de 5 à 6 métrique driftée.
![alt text](<picts/Capture d'écran 2026-05-31 040712.png>)

On voit aussi nos dérives journalières: 
![alt text](<picts/Capture d'écran 2026-05-31 025727.png>)



## Après l'étape 6, expliquez quelle stratégie appliquer.

* Réentrainer en incluant une dummy vacances scolaire semble essentiel dés le départ.

* Réentrainer plus fréquement, attendre d'avoir un an ou deux d'historique.

* inclure de la saisonalité dans le modèle.

* tenter de projeter en group by les métriques d'erreur moyenne (ME, MAE) sur l'heure hr.
```python

    , GroupBy(metric=MeanError(), column_name="hr")  # erreur moyenne par heure
    , GroupBy(metric=MAE(),       column_name="hr")  # MAE par heure

```
Mais qu'il faudrait convertir en variable catégorielle pour le bon fonctionnement (labels() is not supported for non-categorical columns).

Donc pour une prochaine fois ...


# La commande unique pour exécuter le script.

une commande un peu folle, qui active l'env, construit le reporte, allume le serveur web
```
. .venv/bin/activate && python 5_randomforestRegressor.py && evidently ui
```

# OPTIONNEL : Informations supplémentaires qu'il vous sera utile de partager.

## Migration evidently 0.6.x vers 0.7.21

Pas tout à fait du cours, plutôt une mise à jour pour quiconque veux un exemple sur la version evidently 0.7.21 et la réalité de l'open source. Tout le code est dispo, mais pas de SLA ni de garanti de péreinité.

En effet, tous les outils stats, IA, ML avance à marche forcé pour rester dans la course. De nombreuse restructuration ont eu lieu depuis peu, rendant obsolète de nombreux codebase de démo, de présentation ou cours ou examen sur evidently (entre autre).

Donc voici de quoi raccrocher les wagons !

Point notable, evidently, à partir des version 0.7.x à entamer une restructuration complète de son code base

Un sous dossier legacy est apparu avec les version 0.6.x encore disponible ou référencé en version 0.7.x 

Point auquel j'ai été confronté dans mom projet, les ColumnMapping on disparu de la methode run, on applique désormais des fonctions wrappers sur les dataset d'entrée afin de les surcharger pour (re)définir les structures pour Evidently

des compléments objets necessaire à la définition des snapshots et à l'usage des templates d'analyse.

l'UI est devenu plus sobre et élégante, donnant vraiment envie de considérer ces drifts et d'intégrer evidently dans sa stack MLOps.


## Obsolésence de TargetDriftPreset -> par quoi le remplacer
Il adviendra à quiconque se trouvant face à des codes bases pas si ancienne d'être confronté à cette réforme d'evidently

que devient le ColumnMapping, tellement décrit : on passe de l'objet ColumnMapping à DataDefinition qui va s'applique comme un wrapper sur le dataset.
```python
from evidently import ColumnMapping
column_mapping = ColumnMapping()
column_mapping.target = target
column_mapping.prediction = prediction_col
column_mapping.numerical_features = numerical_features
column_mapping.categorical_features = categorical_features

#usage précédent
from evidently.report import Report
from evidently.metric_preset import RegressionPreset

regression_perfomance = Report(metrics=[RegressionPreset()])
regression_perfomance.run(current_data=old_data, reference_data=None, column_mapping=column_mapping)
```
->
```python

from evidently import Report, DataDefinition, Dataset, Regression
from evidently.ui.workspace import Workspace, Project, Snapshot
#-> from evidently.legacy.pipeline.column_mapping import ColumnMapping

data_definition = DataDefinition(regression=[Regression(
    target=target,        # <- nom réel de la colonne target du namespace global
    prediction=prediction, # <- nom réel de la colonne prediction depuis le namespace global
    )]
    ,categorical_columns=[]
    ,numerical_columns=numerical_features+[target,prediction]
) 
#on définit target et prediction, ainsi que de transmettre à evidently la typo de donnée.
#usage nouveau par "enveloppage"
#application du wrapper - reference_jan11 
reference_dataset = Dataset.from_pandas(reference_jan11, data_definition=data_definition )
current_weekset   = Dataset.from_pandas(current_week, data_definition=data_definition )

```
Vous voilà prévenu sur le genre de saute d'hummeur et de volte face possible dans l'open source

Autre point important, des projets de l'open source se précarisent et disparaissent, faute de temps, les mainteneurs se désengagent et les projets académiques, si non soutenu par des initiatives universitaires plus structuréee, se volatilisent. Ainsi, la library openML, pourtant référencé par skit-learn et donc evidently pour ses code books et démo - et bien aujourd'hui les subservices timeoutent et l'accés aux données d'exemple se termine.

Donc exit le ```evidently ui --demo-projects all``` prometeur. Toute la com à revoir !

Notamment pour le **TargetDriftPreset** qui malgré son exsistance dans la partie ***legacy*** de l'application, devient très difficile à pushé au travers des snapshots, la fonctionalité ayant été complètement débouté du nouveau layout applicatif.

Aussi il est possible de revenir au fondamentaux de cette fonction, qui consiste à faire un drift sur la valeur de notre target (resp prediction)

Il apparait alors judicieux d'explorer la customisation de drift metrics au travers d'un tableau de ValueDrift proprement séléctionné.

La démarche documentaire n'est vraiment pas évidente, quand à comprendre le défit de rédiger de telles changement drastiques dans une code base.

Aussi, si l'idée semble judicieuse, à l'éxécution, et notamment du point de vue de la documentation d'évidently, et bien c'est pas si évident, on est un peu *"lost in translation"*.

### Bonus la regressionQuality nouvelle mouture
```python
# from evidently.metrics.regression import (
#     RegressionPredictedVsActualPlot,    # scatter target vs prediction
#      RegressionErrorDistribution,        # distribution des erreurs
#     RegressionErrorPlot,                # erreurs dans le temps
#     RegressionErrorNormality,           # QQ-plot normalité des erreurs
# )-> 
from evidently.presets import RegressionQuality
from evidently.metrics import ValueDrift, MAE, RMSE, R2Score, MeanError

...



```

### le migration plan c'est là

https://docs.evidentlyai.com/faq/migration

## Rappelle des étapes d'installation
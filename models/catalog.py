"""Tunable settings and plain-language explanations for every algorithm.

Each hyperparameter default equals the value the trainer already used, so leaving
the controls untouched reproduces the team's validated results.
"""

from __future__ import annotations

HYPERPARAMETERS = {
    "logistic_regression": [
        {"param": "C", "label": "Regularisation strength C", "kind": "float", "default": 1.0,
         "min": 0.001, "max": 1000.0,
         "help": "Smaller values simplify the model; larger values follow the training data more closely."},
    ],
    "decision_tree": [
        {"param": "max_depth", "label": "Maximum depth (0 = unlimited)", "kind": "int_or_none",
         "default": 0, "min": 0, "max": 50,
         "help": "Limits how many questions the tree may ask. Shallow trees overfit less."},
        {"param": "min_samples_leaf", "label": "Minimum rows per leaf", "kind": "int",
         "default": 1, "min": 1, "max": 100, "help": "Larger leaves give smoother, more general rules."},
    ],
    "gaussian_nb": [],
    "svm": [
        {"param": "C", "label": "Margin penalty C", "kind": "float", "default": 1.0, "min": 0.001, "max": 1000.0,
         "help": "Higher C tolerates fewer training mistakes but can overfit."},
        {"param": "kernel", "label": "Kernel", "kind": "choice", "default": "rbf",
         "options": ["rbf", "linear", "poly", "sigmoid"],
         "help": "The kernel decides the shape of the boundary between classes."},
    ],
    "knn": [
        {"param": "n_neighbors", "label": "Number of neighbours k", "kind": "int", "default": 5, "min": 1, "max": 100,
         "help": "How many nearby training rows vote for the prediction."},
        {"param": "weights", "label": "Vote weighting", "kind": "choice", "default": "uniform",
         "options": ["uniform", "distance"], "help": "With distance, closer neighbours count more."},
    ],
    "random_forest": [
        {"param": "n_estimators", "label": "Number of trees", "kind": "int", "default": 300, "min": 10, "max": 2000,
         "help": "More trees give more stable votes but take longer to train."},
        {"param": "max_depth", "label": "Maximum depth (0 = unlimited)", "kind": "int_or_none",
         "default": 0, "min": 0, "max": 50, "help": "Limits the depth of every tree in the forest."},
    ],
    "neural_network": [
        {"param": "hidden_layer_sizes", "label": "Hidden layers (e.g. 64,32)", "kind": "layers", "default": "32",
         "help": "Neurons per hidden layer, separated by commas."},
        {"param": "alpha", "label": "L2 penalty alpha", "kind": "float", "default": 0.0001, "min": 0.0, "max": 10.0,
         "help": "Higher values discourage large weights and reduce overfitting."},
        {"param": "max_iter", "label": "Maximum training epochs", "kind": "int", "default": 1000, "min": 50,
         "max": 10000, "help": "Training stops earlier if the loss stops improving."},
    ],
}
HYPERPARAMETERS["gaussian_naive_bayes"] = HYPERPARAMETERS["gaussian_nb"]
HYPERPARAMETERS["mlp"] = HYPERPARAMETERS["neural_network"]


def coerce_hyperparameters(model_name: str, values: dict | None) -> dict:
    """Convert UI values into scikit-learn parameters and reject unknown ones."""
    spec = {item["param"]: item for item in HYPERPARAMETERS.get(model_name, [])}
    params = {}
    for name, value in (values or {}).items():
        if name not in spec:
            raise ValueError(f"{name} is not a setting of {model_name}.")
        item = spec[name]
        kind = item["kind"]
        if kind == "int_or_none":
            value = int(value)
            params[name] = None if value == 0 else value
        elif kind == "int":
            params[name] = int(value)
        elif kind == "float":
            params[name] = float(value)
        elif kind == "choice":
            if value not in item["options"]:
                raise ValueError(f"{value} is not a valid {name}.")
            params[name] = value
        elif kind == "layers":
            try:
                layers = tuple(int(part) for part in str(value).replace(" ", "").split(",") if part)
            except ValueError as exc:
                raise ValueError("Hidden layers must be whole numbers separated by commas, e.g. 64,32.") from exc
            if not layers or any(size < 1 or size > 1024 for size in layers):
                raise ValueError("Use one to several hidden layers of 1 to 1024 neurons.")
            params[name] = layers
        if kind in ("int", "float", "int_or_none") and params[name] is not None:
            low, high = item["min"], item["max"]
            if not low <= params[name] <= high:
                raise ValueError(f"{item['label']} must be between {low} and {high}.")
    return params


# Short explanations shown in Configure and in the Guide tab (English, French).
ALGORITHMS = {
    "logistic_regression": (
        "Logistic regression",
        "Computes a weighted sum of the features for each class and turns it into a probability with the "
        "softmax/sigmoid function. Despite its name it is a classifier: it draws linear boundaries between classes. "
        "Fast, interpretable through its coefficients, a strong baseline.",
        "Calcule une somme pondérée des caractéristiques pour chaque classe, transformée en probabilité par la "
        "fonction sigmoïde/softmax. Malgré son nom, c’est un classifieur : il trace des frontières linéaires entre "
        "les classes. Rapide, interprétable grâce à ses coefficients, une bonne référence.",
    ),
    "decision_tree": (
        "Decision tree",
        "Asks a sequence of yes/no questions on the features (for example ‘centroid > 2,000 Hz?’), choosing each "
        "split to make the groups as pure as possible (Gini impurity). Easy to read, but a deep tree memorises the "
        "training data, so limit its depth.",
        "Pose une suite de questions oui/non sur les caractéristiques (par exemple « centroïde > 2 000 Hz ? ») en "
        "choisissant chaque coupure pour rendre les groupes les plus purs possible (impureté de Gini). Facile à "
        "lire, mais un arbre profond mémorise les données : limitez sa profondeur.",
    ),
    "gaussian_nb": (
        "Gaussian Naive Bayes",
        "Applies Bayes’ theorem, assuming every feature follows a normal distribution within each class and that "
        "features are independent given the class. The ‘naive’ independence assumption is rarely true (MFCCs are "
        "correlated), but the model is very fast and needs little data.",
        "Applique le théorème de Bayes en supposant que chaque caractéristique suit une loi normale dans chaque "
        "classe et que les caractéristiques sont indépendantes sachant la classe. Cette hypothèse « naïve » est "
        "rarement vraie (les MFCC sont corrélés), mais le modèle est très rapide et demande peu de données.",
    ),
    "svm": (
        "Support vector machine",
        "Finds the boundary that separates the classes with the widest possible margin. A kernel (RBF by default) "
        "lets that boundary curve by implicitly projecting the data into a higher-dimensional space. Needs scaled "
        "features; often one of the strongest models on medium-sized tables.",
        "Cherche la frontière qui sépare les classes avec la plus grande marge possible. Un noyau (RBF par défaut) "
        "permet à cette frontière de se courber en projetant implicitement les données dans un espace de plus "
        "grande dimension. Nécessite des données normalisées ; souvent l’un des meilleurs modèles sur des tables "
        "de taille moyenne.",
    ),
    "knn": (
        "K-nearest neighbours",
        "Stores the training rows and, for a new row, lets its k closest neighbours (Euclidean distance on scaled "
        "features) vote for the class. No training phase, but prediction is slower and depends heavily on scaling.",
        "Mémorise les lignes d’entraînement et, pour une nouvelle ligne, fait voter ses k plus proches voisins "
        "(distance euclidienne sur des données normalisées). Pas de phase d’apprentissage, mais la prédiction est "
        "plus lente et dépend fortement de la normalisation.",
    ),
    "random_forest": (
        "Random Forest",
        "Trains many decision trees, each on a bootstrap sample of the rows and a random subset of features at "
        "each split, then takes a majority vote. Averaging decorrelated trees reduces overfitting. It also reports "
        "which features it relied on most (feature importance).",
        "Entraîne de nombreux arbres de décision, chacun sur un échantillon bootstrap des lignes et un sous-ensemble "
        "aléatoire de caractéristiques à chaque coupure, puis vote à la majorité. Moyenner des arbres décorrélés "
        "réduit le surapprentissage. Le modèle indique aussi les caractéristiques les plus utilisées (importance).",
    ),
    "neural_network": (
        "Neural network (MLP)",
        "A multilayer perceptron: layers of neurons each computing a weighted sum followed by a ReLU activation. "
        "Weights are learnt by backpropagation with the Adam optimiser. Flexible, but sensitive to scaling and to "
        "its settings, and it can stop before converging.",
        "Un perceptron multicouche : des couches de neurones calculant chacune une somme pondérée suivie d’une "
        "activation ReLU. Les poids sont appris par rétropropagation avec l’optimiseur Adam. Flexible, mais "
        "sensible à la normalisation et aux réglages ; il peut s’arrêter avant de converger.",
    ),
    "simple_linear": (
        "Simple linear regression",
        "Fits a straight line y = a·x + b through one predictor by least squares (minimising the squared errors).",
        "Ajuste une droite y = a·x + b sur une seule variable par les moindres carrés (minimisation des erreurs "
        "au carré).",
    ),
    "multiple_linear": (
        "Multiple linear regression",
        "Extends the line to several predictors: y = a₁x₁ + a₂x₂ + … + b. Each coefficient is the effect of one "
        "feature when the others stay fixed.",
        "Généralise la droite à plusieurs variables : y = a₁x₁ + a₂x₂ + … + b. Chaque coefficient mesure l’effet "
        "d’une variable quand les autres restent fixes.",
    ),
    "polynomial": (
        "Polynomial regression",
        "Adds powers of the predictor (x², x³, …) and fits a linear model on them, so the curve can bend. A high "
        "degree follows noise: compare degrees with cross-validation.",
        "Ajoute les puissances de la variable (x², x³, …) puis ajuste un modèle linéaire, ce qui permet à la "
        "courbe de se plier. Un degré élevé suit le bruit : comparez les degrés par validation croisée.",
    ),
    "kmeans": (
        "K-means",
        "Unsupervised: places k centres, assigns each row to its nearest centre, moves each centre to the mean of "
        "its rows and repeats until stable. Labels are never used; the silhouette score measures how well "
        "separated the groups are.",
        "Non supervisé : place k centres, affecte chaque ligne au centre le plus proche, déplace chaque centre à la "
        "moyenne de ses lignes et recommence jusqu’à stabilité. Les étiquettes ne sont jamais utilisées ; le score "
        "de silhouette mesure la séparation des groupes.",
    ),
}
for alias, name in {"gaussian_naive_bayes": "gaussian_nb", "mlp": "neural_network",
                    "linear_simple": "simple_linear", "linear_multiple": "multiple_linear"}.items():
    ALGORITHMS[alias] = ALGORITHMS[name]


def explain(model_name: str, language: str = "en") -> str:
    """Return the explanation of a model in English or French."""
    _, english, french = ALGORITHMS[model_name]
    return french if language == "fr" else english

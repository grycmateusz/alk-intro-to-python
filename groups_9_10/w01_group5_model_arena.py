"""Group 5 (w01) - model_arena: four car-price models compared fairly on the same cross-validation folds.

Authors: Mateusz, Piotr, Kasia
"""
import numbers

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_base import Analysis

DEFAULT_FEATURES = ("horsepower", "engine-size", "curb-weight", "city-mpg", "width")


def make_models():
    """The four contestants, fresh and untrained: {name: scikit-learn model}.

    baseline   - DummyRegressor: always predicts the mean price of the training cars
    linear     - LinearRegression on the raw features
    knn        - the average price of the 5 most similar cars (features scaled first)
    neural_net - a network with one hidden layer of 32 neurons; features AND price are scaled
                 (TransformedTargetRegressor), because a network learns badly on targets in the thousands
    """
    return {
        "baseline": DummyRegressor(),
        "linear": LinearRegression(),
        "knn": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)),
        "neural_net": TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(),
                                    MLPRegressor(hidden_layer_sizes=(32,), max_iter=5000, random_state=0)),
            transformer=StandardScaler()),
    }


class ModelArena(Analysis):
    """Compare four models that predict a car's price (USD) on exactly the same k folds.

    Every model is scored with k-fold cross-validation (KFold, shuffled, random_state=0), so all four
    see the same training and test cars in every round. The score is the mean absolute error (MAE) in USD:
    how many dollars the predicted price is off, on cars the model did not see in that round.

    Usage:
        arena = ModelArena(cars, folds=5).fit()
        arena.results_                    # mean_mae and std_mae per model, best first
        arena.winner()                    # e.g. "knn"
        arena.clear_winner()              # is the win bigger than the noise of the folds?
        arena.predict("knn", horsepower=100, **{"engine-size": 120, "curb-weight": 2400, "city-mpg": 25, "width": 65})
        arena.plot()
    """
    required_columns = ["price"]

    def __init__(self, data, features=DEFAULT_FEATURES, folds=5):
        """Store the data, the features and the number of folds.

        Args:
            data: the cars table (load_cars()), must have a `price` column
            features: names of the numeric columns the models use (a tuple or list of strings)
            folds: number of cross-validation folds, an int >= 2

        Raises:
            TypeError: data is not a DataFrame (from Analysis)
            ValueError: `price` missing or not numeric, a feature that is not a column, not numeric,
                        repeated or `price` itself, or folds not an int >= 2
        """
        super().__init__(data)
        if not pd.api.types.is_numeric_dtype(self.data["price"]):
            raise ValueError("price must be a numeric column")
        if isinstance(features, str):              # "horsepower" would otherwise become h, o, r, ...
            features = (features,)
        try:
            features = tuple(features)
        except TypeError:
            raise ValueError(f"features must be a tuple or list of column names, got {features!r}") from None
        if len(features) == 0:
            raise ValueError("features must name at least one column")
        if len(set(features)) != len(features):
            raise ValueError(f"a feature is listed twice: {list(features)}")
        if "price" in features:
            raise ValueError("price is the target - it cannot also be a feature")
        unknown = [f for f in features if f not in self.data.columns]
        if unknown:
            raise ValueError(f"unknown features (not columns of the table): {unknown}")
        not_numeric = [f for f in features if not pd.api.types.is_numeric_dtype(self.data[f])]
        if not_numeric:
            raise ValueError(f"features must be numeric columns, these are not: {not_numeric}")
        if isinstance(folds, bool) or not isinstance(folds, numbers.Integral) or folds < 2:
            raise ValueError(f"folds must be an int >= 2, got {folds!r}")
        self.features = features
        self.folds = int(folds)
        self._full_models = {}                     # models trained on ALL cars, made on the first predict()

    def fit(self):
        """Cross-validate the four models on the same folds.

        Cars with a missing feature or price are dropped first (e.g. the 2 cars without horsepower).
        The folds are our own KFold(folds, shuffle=True, random_state=0) object passed as `cv=`:
        a plain number (cv=5) would make unshuffled folds, and the data file is sorted by make.
        Stores in self.results_ a DataFrame: index `model`, columns `mean_mae`, `std_mae`
        (whole USD; std over the folds with ddof=1, like pandas), sorted best (lowest mean MAE) first.
        Also keeps self.X_, self.y_ (the cars used) and self.fold_maes_ (MAE of every model in every fold).

        Raises:
            ValueError: fewer complete cars than folds

        Returns:
            self
        """
        clean = self.data.dropna(subset=list(self.features) + ["price"])
        self.X_ = clean[list(self.features)]
        self.y_ = clean["price"]
        if len(clean) < self.folds:
            raise ValueError(f"only {len(clean)} complete cars - fewer than {self.folds} folds")
        kfold = KFold(self.folds, shuffle=True, random_state=0)       # the SAME folds for every model

        fold_maes = {}
        for name, model in make_models().items():
            scores = cross_val_score(model, self.X_, self.y_, cv=kfold, scoring="neg_mean_absolute_error")
            fold_maes[name] = -scores                                   # scikit-learn returns minus MAE
        self.fold_maes_ = pd.DataFrame(fold_maes, index=pd.RangeIndex(1, self.folds + 1, name="fold"))

        table = pd.DataFrame({"mean_mae": self.fold_maes_.mean(), "std_mae": self.fold_maes_.std()})
        table.index.name = "model"
        self._exact = table.sort_values("mean_mae")                    # unrounded, used by clear_winner()
        self.results_ = self._exact.round(0).astype(int)
        self._full_models = {}                                          # a new fit forgets old trained models
        return self

    def winner(self):
        """The name of the model with the lowest mean MAE (str).

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        return str(self.results_.index[0])

    def clear_winner(self):
        """True if the runner-up's mean MAE is higher than the winner's by MORE than the winner's std.

        If the gap is smaller than the fold-to-fold noise, the ranking could flip with other folds.

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        best, second = self._exact.iloc[0], self._exact.iloc[1]        # exact values, not the rounded table
        return bool(second["mean_mae"] - best["mean_mae"] > best["std_mae"])

    def predict(self, model_name, **car):
        """The price (whole USD, int) of ONE car, from one model trained on ALL the complete cars.

        Args:
            model_name: "baseline", "linear", "knn" or "neural_net"
            **car: one value per feature, e.g. horsepower=100. Names with a dash need a dict:
                   arena.predict("knn", **{"engine-size": 120, ...})

        Raises:
            RuntimeError: if fit() was not called
            ValueError: unknown model, a missing feature, an unknown feature, or a value that is not a number
        """
        self.check_fitted()
        if not isinstance(model_name, str) or model_name not in self.results_.index:
            raise ValueError(f"unknown model {model_name!r}, choose from {list(self.results_.index)}")
        missing = [f for f in self.features if f not in car]
        if missing:
            raise ValueError(f"the car is missing the features {missing}")
        extra = [k for k in car if k not in self.features]
        if extra:
            raise ValueError(f"unknown features {extra} - this arena uses {list(self.features)}")
        for name, value in car.items():
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not np.isfinite(value):
                raise ValueError(f"{name} must be a number, got {value!r}")

        if model_name not in self._full_models:                         # train once per model, then reuse
            self._full_models[model_name] = make_models()[model_name].fit(self.X_, self.y_)
        one_car = pd.DataFrame([car])[list(self.features)]              # one row, same columns as in training
        return int(round(float(self._full_models[model_name].predict(one_car)[0])))

    def plot(self, ax=None):
        """Bars of mean_mae per model with std_mae as error bars (the noise of the folds). Returns the Axes.

        Args:
            ax: a matplotlib Axes to draw on; None = a new figure

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 3.5))
        winner = self.winner()
        colors = ["#148A56" if name == winner else "#9C9174" for name in self.results_.index]
        ax.bar(self.results_.index, self.results_["mean_mae"], yerr=self.results_["std_mae"],
               capsize=6, color=colors)
        ax.set_ylabel("MAE (USD) - lower is better")
        ax.set_title(f"Car price error, {self.folds}-fold cross-validation")
        return ax

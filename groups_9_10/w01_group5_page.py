"""Group 5 - Which model prices cars best, fairly compared?"""
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from ml_base import load_cars
from w01_group5_model_arena import ModelArena

st.title("🏁 Which model prices cars best - fairly compared?")
st.caption("Card 5 · Team: Mateusz, Piotr, Kasia")


@st.cache_resource                                   # 4 models x k folds are trained ONCE per value of `folds`
def get_arena(folds):
    return ModelArena(load_cars(), folds=folds).fit()


folds = st.select_slider("Number of cross-validation folds", options=[3, 5, 10], value=5)
arena = get_arena(folds)
results, fold_maes = arena.results_, arena.fold_maes_
best, runner_up = results.index[0], results.index[1]
gap = results.loc[runner_up, "mean_mae"] - results.loc[best, "mean_mae"]
clear = arena.clear_winner()
n_cars = len(arena.X_)

st.header("1️⃣ What we built")
st.markdown(f"""
`ModelArena(cars, features, folds)` - four models predict the price of a 1985 car from **{len(arena.features)} features**
({", ".join(arena.features)}), all scored on **the same {folds} shuffled folds** ({n_cars} cars with complete data).
`.fit()` → mean and std of the MAE per model · `.winner()` · `.clear_winner()` · `.predict(model, **car)` → one price · `.plot()`

*MAE = mean absolute error: how many dollars the predicted price is off, on cars the model did **not** see in that round.*
""")

st.header("2️⃣ Our answer to the board")
col1, col2, col3 = st.columns(3)
col1.metric(f"Winner: {best}", f"${results.loc[best, 'mean_mae']:,} off",
            help="mean MAE over the folds, test cars only")
col2.metric("Baseline: always the average price", f"${results.loc['baseline', 'mean_mae']:,} off")
col3.metric("Clear win?", "Yes" if clear else "No",
            help=f"Clear = {runner_up} is worse than {best} by more than {best}'s std across the folds")
col3.caption(f"gap to {runner_up}: \\${gap:,} · {best}'s std: \\${results.loc[best, 'std_mae']:,}")

left, right = st.columns([3, 2])
fig = Figure(figsize=(6, 3.5))                       # not pyplot: safe when several visitors use the page at once
arena.plot(ax=fig.subplots())
left.pyplot(fig)
right.dataframe(results.rename(columns={"mean_mae": "mean MAE ($)", "std_mae": "std ($)"}))
right.caption("Best first. std = how much the error moves from fold to fold (ddof=1).")

st.markdown(f"""
**Use {best}, {"a clear win" if clear else "but don't call it a clear win"}.** Every real model cuts the baseline error by
more than half. The gap between **{best}** and **{runner_up}** (\\${gap:,}) is {"bigger" if clear else "smaller"} than the
fold-to-fold noise of {best} (\\${results.loc[best, 'std_mae']:,}). kNN won with 3, 5 and 10 folds, and it is the easiest
model to explain: the average price of the 5 most similar cars. The linear model is the weakest of the real models.
""")

st.header("🎛️ Try it yourself: price one car")
model_name = st.selectbox("Model", list(results.index))
X = arena.X_
c1, c2 = st.columns(2)
weight_min, weight_max = int(X["curb-weight"].min()) // 10 * 10, -(-int(X["curb-weight"].max()) // 10) * 10
car = {
    "horsepower": c1.slider("Horsepower", int(X["horsepower"].min()), int(X["horsepower"].max()), 100),
    "engine-size": c1.slider("Engine size (cubic inches)", int(X["engine-size"].min()), int(X["engine-size"].max()), 120),
    "curb-weight": c1.slider("Curb weight (lbs)", weight_min, weight_max, 2400, step=10),
    "city-mpg": c2.slider("City mpg", int(X["city-mpg"].min()), int(X["city-mpg"].max()), 25),
    "width": c2.slider("Width (inches)", float(X["width"].min()), float(X["width"].max()), 65.5, step=0.1),
}
price = arena.predict(model_name, **car)
c2.metric(f"Price from {model_name}", f"${price:,}" if price >= 0 else f"-${-price:,}",
          help=f"typical error of this model: about {results.loc[model_name, 'mean_mae']:,} USD")
if price < 0:
    c2.warning("A negative price: this car is far from the real cars in our data, and the model extrapolates.")
with st.expander("All four models for this car"):
    st.table(pd.Series({name: f"${arena.predict(name, **car):,}" for name in results.index}, name="price"))

best_errors = fold_maes[best]
beats = int((fold_maes[runner_up] < best_errors).sum())
st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown(f"""
- **The noise of the folds:** with only {n_cars} cars and {folds} folds, one test fold holds about {n_cars // folds} cars.
  {best}'s error moves from about \\${best_errors.min():,.0f} to \\${best_errors.max():,.0f} between folds, and in
  {beats} of the {folds} folds {runner_up} beats {best}. Another split could reorder the top two - that is why
  "clear win?" says **{"Yes" if clear else "No"}**.
- **Old and small data:** 1985 US prices of {n_cars} cars. A slider combination far from real cars (a light car with 260 hp)
  gives a number, but no model has seen such a car - the linear model can even give a negative price.
- **Without scaling the price** the neural network is useless (5 folds): the same network without `TransformedTargetRegressor`
  is about \\$10,800 off - worse than the baseline (about \\$5,900). It runs out of its 5,000 training rounds while its predictions
  are still far too low (median about \\$2,300; the median real price is about \\$10,300).
- **Careful with `cv=`:** `cross_val_score(..., cv=5)` with a plain number makes folds **without shuffling** (the data file is
  sorted by make). We pass our own `KFold(shuffle=True, random_state=0)`, so the folds are shuffled and identical for all four models.
- **AI:** the AI's first draft of this section invented a "what the AI got wrong" story that never happened, and said the
  unscaled network is "almost the baseline" - in fact it is worse. Later an AI review found that this section had numbers
  for 5 folds only, which contradicted the table at 3 folds. Now they are computed for the chosen number of folds.
""")

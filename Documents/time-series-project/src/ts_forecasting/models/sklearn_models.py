from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
)


def create_random_forest(
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=1,  # Նոր պարամետր
    random_state=42,
):
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,  # Նոր տող
        random_state=random_state,
        n_jobs=-1,
    )

    return model


def create_gradient_boosting(
    n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
):
    model = GradientBoostingRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state,
    )

    return model

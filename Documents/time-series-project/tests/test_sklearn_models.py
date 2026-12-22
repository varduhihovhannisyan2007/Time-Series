from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

from ts_forecasting.models.sklearn_models import (
    create_gradient_boosting,
    create_random_forest,
)

# Random Forest tests

def test_create_random_forest_returns_correct_model():
    model = create_random_forest()

    assert isinstance(model, RandomForestRegressor)


def test_create_random_forest_default_parameters():
    model = create_random_forest()

    assert model.n_estimators == 200
    assert model.max_depth == 10
    assert model.min_samples_leaf == 1
    assert model.random_state == 42
    assert model.n_jobs == -1


def test_create_random_forest_custom_parameters():
    model = create_random_forest(
        n_estimators=100,
        max_depth=5,
        min_samples_leaf=3,
        random_state=123,
    )

    assert model.n_estimators == 100
    assert model.max_depth == 5
    assert model.min_samples_leaf == 3
    assert model.random_state == 123
    assert model.n_jobs == -1


# Gradient Boosting tests

def test_create_gradient_boosting_returns_correct_model():
    model = create_gradient_boosting()

    assert isinstance(model, GradientBoostingRegressor)


def test_create_gradient_boosting_default_parameters():
    model = create_gradient_boosting()

    assert model.n_estimators == 200
    assert model.learning_rate == 0.05
    assert model.max_depth == 3
    assert model.random_state == 42


def test_create_gradient_boosting_custom_parameters():
    model = create_gradient_boosting(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        random_state=123,
    )

    assert model.n_estimators == 100
    assert model.learning_rate == 0.1
    assert model.max_depth == 4
    assert model.random_state == 123

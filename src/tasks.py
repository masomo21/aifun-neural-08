import typing

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, classification_report, accuracy_score

import keras

sns.set_style('whitegrid')


# Quality thresholds for the classification task:
# 0-5 -> Low (0), 6-7 -> Medium (1), 8-10 -> High (2)
QUALITY_BINS = [-1, 5, 7, 10]
CLASS_NAMES = ['Low', 'Medium', 'High']


def load_data(red_path: str, white_path: str) -> pd.DataFrame:
    """
    Loading and combining datasets of red and white wine.

    The 'type' column ('red' or 'white') is added as the last column.
    Column names are stripped of spaces before merging, and rows with
    missing values are dropped.

    Raises:
        ValueError: If the two files have different columns. Otherwise the
            merge would fill the gaps with NaN and dropna() would silently
            delete one of the datasets.
    """
    frames = []
    for path, wine_type in ((red_path, 'red'), (white_path, 'white')):
        frame = pd.read_csv(path, sep=';')
        frame.columns = frame.columns.str.strip()
        frame['type'] = wine_type
        frames.append(frame)

    different = set(frames[0].columns) ^ set(frames[1].columns)
    if different:
        raise ValueError('The datasets have different columns: '
                         f'{sorted(different)}')

    return pd.concat(frames, ignore_index=True).dropna().reset_index(drop=True)


def remove_outliers(df: pd.DataFrame, features: pd.Index) -> pd.DataFrame:
    """
    Removing outliers from the dataset using the IQR method.

    The bounds of every feature are computed on the original data, so the
    result does not depend on the order of the features. A row is removed
    if at least one of its feature values is outside the bounds.
    """
    values = df[list(features)]
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    inside = (values >= q1 - 1.5 * iqr) & (values <= q3 + 1.5 * iqr)
    return df[inside.all(axis=1)].reset_index(drop=True)


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Standardization of features (the scaler is fitted on train only)."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled


def encode_categorical_variables(data: pd.DataFrame) -> pd.DataFrame:
    """
    Encoding the 'type' column with LabelEncoder (red -> 0, white -> 1).

    The encoder is fitted on both known types, so the codes stay the same
    even if the data contains wines of only one type.
    """
    data_encoded = data.copy()
    encoder = LabelEncoder().fit(['red', 'white'])
    data_encoded['type'] = encoder.transform(data_encoded['type'])

    return data_encoded


def check_quality(quality: pd.Series) -> None:
    """
    Checking that every quality rating is a number from 0 to 10.

    Missing values are checked separately: in nullable pandas columns
    between() gives <NA> for them and all() skips <NA>.

    Raises:
        ValueError: If a rating is missing or outside 0-10.
    """
    missing = int(quality.isna().sum())
    if missing:
        raise ValueError(f"'quality' has {missing} missing value(s)")
    if not quality.between(0, 10).all():
        raise ValueError("'quality' must be from 0 to 10")


def prepare_regression_data(
        data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Preparing data for the regression task.

    X contains all columns except 'quality' and 'type', y is 'quality'.
    """
    check_quality(data['quality'])

    X = data.drop(columns=['quality', 'type'], errors='ignore')
    y = data['quality']

    return X, y


def build_regression_model(input_dim: int) -> keras.Model:
    """
    Creating a neural network regressor.

    The output layer has one neuron and no activation function.
    """
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(input_dim, activation='relu'),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dense(1),
    ])
    model.compile(loss='mean_squared_error', optimizer='adam', metrics=['mse'])

    return model


def train_regression_model(model: keras.Model,
                           X_train: pd.DataFrame,
                           y_train: pd.Series,
                           epochs: int = 50,
                           batch_size: int = 32) -> keras.callbacks.History:
    """Training the neural network regressor (20% of train is validation)."""
    return model.fit(np.asarray(X_train),
                     np.asarray(y_train),
                     epochs=epochs,
                     batch_size=batch_size,
                     validation_split=0.2,
                     verbose=1)


def evaluate_regression_model(
        model: keras.Model, X_test: pd.DataFrame,
        y_test: pd.Series) -> dict[str, float | np.ndarray]:
    """Evaluating the neural network regressor with MSE and R2."""
    # predict() returns shape (n, 1), the metrics need shape (n,)
    predictions = model.predict(np.asarray(X_test), verbose=0).ravel()

    return {
        'MSE': mean_squared_error(y_test, predictions),
        'R2': r2_score(y_test, predictions),
    }


def prepare_classification_data(
        data: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Preparing data for the classification task.

    Quality is converted to a class (0 - Low, 1 - Medium, 2 - High) and then
    to a one-hot vector. X does not contain 'quality' or the class itself,
    otherwise the model would see the answer. The wine type stays in X as
    a feature (red -> 0, white -> 1); it is encoded here if it is still text.

    Raises:
        ValueError: If a quality rating is missing or outside 0-10.
    """
    check_quality(data['quality'])

    data = data.copy()
    if 'type' in data and not pd.api.types.is_numeric_dtype(data['type']):
        data = encode_categorical_variables(data)
    data['quality_class'] = pd.cut(data['quality'],
                                   bins=QUALITY_BINS,
                                   labels=False)

    X = data.drop(columns=['quality', 'quality_class'])
    # num_classes is explicit: always 3 columns, even if a class is absent
    y = keras.utils.to_categorical(data['quality_class'],
                                   num_classes=len(CLASS_NAMES))

    return X, y


def build_classification_model(input_dim: int,
                               num_classes: int) -> keras.Model:
    """
    Creating a neural network classifier.

    The softmax output gives a probability for each class.
    """
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(input_dim, activation='relu'),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dense(num_classes, activation='softmax'),
    ])
    model.compile(loss='categorical_crossentropy',
                  optimizer='adam',
                  metrics=['accuracy'])

    return model


def train_classification_model(model: keras.Model,
                               X_train: pd.DataFrame,
                               y_train: np.ndarray,
                               epochs: int = 50,
                               batch_size: int = 32
                               ) -> keras.callbacks.History:
    """Training the neural network classifier (20% of train is validation)."""
    return model.fit(np.asarray(X_train),
                     np.asarray(y_train),
                     epochs=epochs,
                     batch_size=batch_size,
                     validation_split=0.2,
                     verbose=1)


def evaluate_classification_model(
        model: keras.Model, X_test: pd.DataFrame,
        y_test: np.ndarray) -> dict[str, float | str | dict]:
    """
    Evaluating the neural network classifier.

    One-hot labels and predicted probabilities are converted back to class
    numbers with argmax.
    """
    probabilities = model.predict(np.asarray(X_test), verbose=0)
    predicted = np.argmax(probabilities, axis=1)
    actual = np.argmax(np.asarray(y_test), axis=1)

    num_classes = probabilities.shape[1]
    names = CLASS_NAMES if num_classes == len(CLASS_NAMES) else None

    return {
        # all classes are listed, even if one is absent from the test set
        'report': classification_report(actual,
                                        predicted,
                                        labels=list(range(num_classes)),
                                        target_names=names,
                                        zero_division=0),
        'accuracy': accuracy_score(actual, predicted),
    }


def main():
    # Fixed seed: the same weights and results on every run
    keras.utils.set_random_seed(42)

    # Loading data
    data = load_data('winequality-red.csv', 'winequality-white.csv')

    # Removing outliers
    features = data.columns[:-2]  # Without 'quality' and 'type'
    data = remove_outliers(data, features)

    # Encoding categorical variables
    data = encode_categorical_variables(data)

    # Regression task
    X_reg, y_reg = prepare_regression_data(data)
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42)

    # Feature scaling
    X_train_scaled_reg, X_test_scaled_reg = scale_features(
        X_train_reg, X_test_reg)

    reg_model = build_regression_model(X_train_scaled_reg.shape[1])
    train_regression_model(reg_model, X_train_scaled_reg, y_train_reg)
    regression_results = evaluate_regression_model(reg_model,
                                                   X_test_scaled_reg,
                                                   y_test_reg)
    print("Regression results:")
    print(f"MSE - {regression_results['MSE']:.4f}")
    print(f"R2 - {regression_results['R2']:.4f}")

    # Classification task
    X_clf, y_clf = prepare_classification_data(data)

    X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
        X_clf, y_clf, test_size=0.2, random_state=42)

    # Feature scaling
    X_train_scaled_clf, X_test_scaled_clf = scale_features(
        X_train_clf, X_test_clf)

    clf_model = build_classification_model(X_train_scaled_clf.shape[1],
                                           y_clf.shape[1])
    train_classification_model(clf_model, X_train_scaled_clf, y_train_clf)

    classification_results = evaluate_classification_model(
        clf_model, X_test_scaled_clf, y_test_clf)
    print("\nClassification results:")
    print(f"Accuracy: {classification_results['accuracy']:.4f}")
    print("Classification report:")
    print(classification_results['report'])


if __name__ == "__main__":
    main()

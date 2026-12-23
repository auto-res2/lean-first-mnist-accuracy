import io
import json
from pathlib import Path
from typing import Annotated

import numpy
import pydantic
import torch
from numpy.typing import NDArray

VALIDATION = pydantic.ConfigDict(arbitrary_types_allowed=True)


@pydantic.validate_call(config=VALIDATION, validate_return=True)
def load_dataset(
    path: str = "data/mnist.npz",
) -> tuple[
    NDArray[numpy.uint8],
    NDArray[numpy.uint8],
    NDArray[numpy.uint8],
    NDArray[numpy.uint8],
]:
    archive = numpy.load(io.BytesIO(Path(path).read_bytes()))
    return archive["x_train"], archive["y_train"], archive["x_test"], archive["y_test"]


@pydantic.validate_call(config=VALIDATION, validate_return=True)
def preprocess_images(
    images: NDArray[numpy.uint8], divisor: int = 255
) -> NDArray[numpy.float32]:
    return images.astype(numpy.float32).reshape(len(images), -1) / divisor


def make_generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


@pydantic.validate_call(config=VALIDATION, validate_return=True)
def initialize_model(generator: torch.Generator) -> torch.nn.Sequential:
    model = torch.nn.Sequential(
        torch.nn.Linear(784, 512), torch.nn.ReLU(), torch.nn.Linear(512, 10)
    )
    for layer in model:
        if isinstance(layer, torch.nn.Linear):
            bound = layer.in_features**-0.5
            torch.nn.init.uniform_(layer.weight, -bound, bound, generator=generator)
            torch.nn.init.uniform_(layer.bias, -bound, bound, generator=generator)
    return model


def train_epoch(
    model: torch.nn.Sequential,
    optimizer: torch.optim.Adam,
    loss_function: torch.nn.CrossEntropyLoss,
    features: NDArray[numpy.float32],
    labels: NDArray[numpy.uint8],
    batch_size: int,
) -> None:
    model.train()
    for start in range(0, len(features), batch_size):
        inputs = torch.from_numpy(features[start : start + batch_size])
        targets = torch.from_numpy(labels[start : start + batch_size]).long()
        optimizer.zero_grad()
        loss = loss_function(model(inputs), targets)
        loss.backward()
        optimizer.step()


@pydantic.validate_call(config=VALIDATION, validate_return=True)
def train_model(
    model: torch.nn.Sequential,
    features: NDArray[numpy.float32],
    labels: NDArray[numpy.uint8],
    epochs: int = 5,
    batch_size: int = 100,
    learning_rate: float = 0.001,
) -> torch.nn.Sequential:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        train_epoch(model, optimizer, loss_function, features, labels, batch_size)
    return model


@pydantic.validate_call(config=VALIDATION, validate_return=True)
def predict_labels(
    model: torch.nn.Sequential, features: NDArray[numpy.float32]
) -> NDArray[numpy.int64]:
    model.eval()
    with torch.no_grad():
        return torch.argmax(model(torch.from_numpy(features)), dim=1).numpy()


@pydantic.validate_call(config=VALIDATION, validate_return=True)
def compute_accuracy(
    predicted_labels: NDArray[numpy.int64], true_labels: NDArray[numpy.uint8]
) -> Annotated[float, pydantic.Field(ge=0, le=1)]:
    return float(numpy.mean(predicted_labels == true_labels))


def write_metrics(accuracy: float, path: str = "results/metrics.json") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps({"accuracy": accuracy, "accuracy_computed": [True]})
    )


def main() -> None:
    train_images, train_labels, test_images, test_labels = load_dataset()
    train_features = preprocess_images(train_images)
    test_features = preprocess_images(test_images)
    model = initialize_model(make_generator(0))
    model = train_model(model, train_features, train_labels)
    predicted_labels = predict_labels(model, test_features)
    write_metrics(compute_accuracy(predicted_labels, test_labels))


if __name__ == "__main__":
    main()

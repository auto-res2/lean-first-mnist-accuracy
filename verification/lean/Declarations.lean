import MlReliabilityConditions
import CodeSpecificationTemplate

open MlReliabilityConditions

def declaredCommit : String := "7175f783e3122b2ddc8656f6cde93aad1857b3ad"

namespace Specifications

structure NdArray (α : Type) where
  shape : List Nat
  values : List α

structure Model where
  parameters : List Float32

inductive Part where
  | part

axiom Library.pathlib.Path.read_bytes : Part

axiom Library.io.BytesIO : Part

axiom Library.numpy.load : Part

axiom Library.numpy.ndarray.astype : Part

axiom Library.numpy.ndarray.reshape : Part

axiom Library.numpy.mean : Part

axiom Library.torch.Generator : Type

axiom Library.torch.nn.Linear : Nat → Nat → Part

axiom Library.torch.nn.ReLU : Part

axiom Library.torch.nn.init.uniform_ : Part

axiom Library.torch.nn.Module.eval : Part

axiom Library.torch.nn.CrossEntropyLoss : Part

axiom Library.torch.optim.Adam : Part

axiom Library.torch.Tensor.backward : Part

axiom Library.torch.from_numpy : Part

axiom Library.torch.no_grad : Part

axiom Library.torch.argmax : Part

structure LoadConfiguration where
  path : String
  readBytes : Part
  openBytes : Part
  load : Part

structure PreprocessConfiguration where
  divisor : Nat
  convertType : Part
  reshape : Part

structure InitializeConfiguration where
  layers : List Part
  drawUniform : Part

structure TrainConfiguration where
  optimizer : Part
  lossFunction : Part
  gradient : Part
  toTensor : Part
  epochs : Nat
  batchSize : Nat
  learningRate : Rat

structure PredictConfiguration where
  toTensor : Part
  evaluationMode : Part
  withoutGradient : Part
  largestIndex : Part

structure MetricConfiguration where
  mean : Part

noncomputable def loadSpec : Specification :=
  { Configuration := LoadConfiguration
    configuration := { path := "data/mnist.npz", readBytes := Library.pathlib.Path.read_bytes, openBytes := Library.io.BytesIO, load := Library.numpy.load }
    Input := PUnit
    Output := NdArray UInt8 × NdArray UInt8 × NdArray UInt8 × NdArray UInt8
    inputRange := fun _ _ => True
    outputRange := fun _ result => ∃ trainCount testCount, result.1.shape = [trainCount, 28, 28] ∧ result.2.1.shape = [trainCount] ∧ result.2.2.1.shape = [testCount, 28, 28] ∧ result.2.2.2.shape = [testCount]
    behavior := { file := "src/run_experiment.py", function := "load_dataset", inputs := [] } }

noncomputable def preprocessSpec : Specification :=
  { Configuration := PreprocessConfiguration
    configuration := { divisor := 255, convertType := Library.numpy.ndarray.astype, reshape := Library.numpy.ndarray.reshape }
    Input := NdArray UInt8
    Output := NdArray Float32
    inputRange := fun _ images => ∃ count, images.shape = [count, 28, 28]
    outputRange := fun _ result => (∃ count, result.shape = [count, 784]) ∧ ∀ value ∈ result.values, 0 ≤ value ∧ value ≤ 1
    behavior := { file := "src/run_experiment.py", function := "preprocess_images", inputs := ["images"] } }

noncomputable def initializeSpec : Specification :=
  { Configuration := InitializeConfiguration
    configuration := { layers := [Library.torch.nn.Linear 784 512, Library.torch.nn.ReLU, Library.torch.nn.Linear 512 10], drawUniform := Library.torch.nn.init.uniform_ }
    Input := Library.torch.Generator
    Output := Model
    inputRange := fun _ _ => True
    outputRange := fun _ _ => True
    behavior := { file := "src/run_experiment.py", function := "initialize_model", inputs := ["generator"] } }

noncomputable def trainSpec : Specification :=
  { Configuration := TrainConfiguration
    configuration := { optimizer := Library.torch.optim.Adam, lossFunction := Library.torch.nn.CrossEntropyLoss, gradient := Library.torch.Tensor.backward, toTensor := Library.torch.from_numpy, epochs := 5, batchSize := 100, learningRate := 1 / 1000 }
    Input := Model × NdArray Float32 × NdArray UInt8
    Output := Model
    inputRange := fun _ (_, features, labels) => ∃ count, features.shape = [count, 784] ∧ labels.shape = [count]
    outputRange := fun _ _ => True
    behavior := { file := "src/run_experiment.py", function := "train_model", inputs := ["model", "features", "labels"] } }

noncomputable def predictSpec : Specification :=
  { Configuration := PredictConfiguration
    configuration := { toTensor := Library.torch.from_numpy, evaluationMode := Library.torch.nn.Module.eval, withoutGradient := Library.torch.no_grad, largestIndex := Library.torch.argmax }
    Input := Model × NdArray Float32
    Output := NdArray Int64
    inputRange := fun _ (_, features) => ∃ count, features.shape = [count, 784]
    outputRange := fun _ result => (∃ count, result.shape = [count]) ∧ ∀ value ∈ result.values, 0 ≤ value ∧ value ≤ 9
    behavior := { file := "src/run_experiment.py", function := "predict_labels", inputs := ["model", "features"] } }

noncomputable def metricSpec : Specification :=
  { Configuration := MetricConfiguration
    configuration := { mean := Library.numpy.mean }
    Input := NdArray Int64 × NdArray UInt8
    Output := Float
    inputRange := fun _ (predictedLabels, trueLabels) => predictedLabels.shape = trueLabels.shape
    outputRange := fun _ result => 0 ≤ result ∧ result ≤ 1
    behavior := { file := "src/run_experiment.py", function := "compute_accuracy", inputs := ["predicted_labels", "true_labels"] } }

end Specifications

def mnistLocation : String := "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"

def mnist : DeclaredDataset :=
  { name := "mnist"
    location := mnistLocation
    checksum := "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
    fields := [
      { name := "x_test", type := "uint8", count := 10000, shape := [28, 28] },
      { name := "x_train", type := "uint8", count := 60000, shape := [28, 28] },
      { name := "y_test", type := "uint8", count := 10000, shape := [] },
      { name := "y_train", type := "uint8", count := 60000, shape := [] } ] }

def loading : DeclaredLoad :=
  { function := { name := "run_experiment.load_dataset", specification := "loadSpec", settings := [("path", "\"data/mnist.npz\"")] }
    callCount := .exactly 1
    features := ["x_train", "x_test"]
    targets := ["y_train", "y_test"]
    answerFile := none
    evaluationFunctions := ["run_experiment.compute_accuracy"]
    testData := { locations := [mnist.location], rowHashes := [] } }

def preprocessing : DeclaredPreprocess :=
  { function := { name := "run_experiment.preprocess_images", specification := "preprocessSpec", settings := [("divisor", "255")] }
    callCount := .exactly 2
    seed := none
    generator := none }

def initialization : DeclaredInitialize :=
  { function := { name := "run_experiment.initialize_model", specification := "initializeSpec", settings := [] }
    layers := [{ kind := "Linear", size := [784, 512] }, { kind := "ReLU", size := [] }, { kind := "Linear", size := [512, 10] }]
    seed := some 0
    generator := some "torch._C.Generator" }

def training : DeclaredTraining :=
  { function := { name := "run_experiment.train_model", specification := "trainSpec", settings := [] }
    epochFunction := "run_experiment.train_epoch"
    seed := none
    generator := none }

def trainingSettings : DeclaredTrainingSettings :=
  { settings := [("epochs", "5"), ("batch_size", "100"), ("learning_rate", "0.001")]
    epochs := .exactly 5
    ranges := none }

def inference : DeclaredInference :=
  { function := { name := "run_experiment.predict_labels", specification := "predictSpec", settings := [] }
    mode := "eval"
    targets := ["y_train", "y_test"]
    seed := none
    generator := none }

def evaluation : DeclaredEvaluate :=
  { function := { name := "run_experiment.compute_accuracy", specification := "metricSpec", settings := [] }
    failedValue := 0
    output := "accuracy"
    flagOutput := "accuracy_computed"
    outputFile := "results/metrics.json"
    outputWriters := ["run_experiment.write_metrics"] }

def threshold : ℚ := 97 / 100

def returnedBy (record : Record) (name : String) : List ObservedValue := (record.callsOf name).flatMap (·.returned)

def mnistFile (record : Record) : ObservedDatasetFile := record.datasetDownloads.headD default

def loaded (record : Record) : List ObservedValue := returnedBy record loading.function.name

def trainImages (record : Record) : List ObservedValue := (loaded record).take 1

def trainLabels (record : Record) : List ObservedValue := ((loaded record).drop 1).take 1

def testImages (record : Record) : List ObservedValue := ((loaded record).drop 2).take 1

def testLabels (record : Record) : List ObservedValue := ((loaded record).drop 3).take 1

def trainFeatures (record : Record) : List ObservedValue := (returnedBy record preprocessing.function.name).take 1

def testFeatures (record : Record) : List ObservedValue := ((returnedBy record preprocessing.function.name).drop 1).take 1

def initialModel (record : Record) : List ObservedValue := returnedBy record initialization.function.name

def trainedModel (record : Record) : List ObservedValue := returnedBy record training.function.name

def predictions (record : Record) : List ObservedValue := returnedBy record inference.function.name

def accuracy (record : Record) : List ObservedValue := returnedBy record evaluation.function.name

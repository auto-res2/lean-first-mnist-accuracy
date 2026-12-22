import MlReliabilityConditions
import CodeSpecificationTemplate

open MlReliabilityConditions

/-- 実験コードの commit。 -/
def declaredCommit : String := "0000000000000000000000000000000000000000"

/-! ## 仕様 S -/

namespace Specifications

/-- 配列。shape は形、values は要素を行の順に並べたもの。 -/
structure NdArray (α : Type) where
  shape : List Nat
  values : List α

/-- モデル。parameters は、重みとバイアスの値。 -/
structure Model where
  parameters : List Float32

/-- ライブラリの部品（関数、クラス、メソッド）。 -/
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

/-- 読み込みの構成。 -/
structure LoadConfiguration where
  path : String
  readBytes : Part
  openBytes : Part
  load : Part

/-- 前処理の構成。 -/
structure PreprocessConfiguration where
  divisor : Nat
  convertType : Part
  reshape : Part

/-- 初期化の構成。 -/
structure InitializeConfiguration where
  layers : List Part
  drawUniform : Part

/-- 学習の構成。 -/
structure TrainConfiguration where
  optimizer : Part
  lossFunction : Part
  gradient : Part
  toTensor : Part
  epochs : Nat
  batchSize : Nat
  learningRate : Rat

/-- 推論の構成。 -/
structure PredictConfiguration where
  toTensor : Part
  evaluationMode : Part
  withoutGradient : Part
  largestIndex : Part

/-- 評価指標の構成。 -/
structure MetricConfiguration where
  mean : Part

/-- ファイル path を読み、訓練の画像、訓練のラベル、テストの画像、テストのラベルを返す。 -/
noncomputable def loadSpec : Specification :=
  { Configuration := LoadConfiguration
    configuration := { path := "data/mnist.npz", readBytes := Library.pathlib.Path.read_bytes, openBytes := Library.io.BytesIO, load := Library.numpy.load }
    Input := PUnit
    Output := NdArray UInt8 × NdArray UInt8 × NdArray UInt8 × NdArray UInt8
    inputRange := fun _ _ => True
    outputRange := fun _ result => ∃ trainCount testCount, result.1.shape = [trainCount, 28, 28] ∧ result.2.1.shape = [trainCount] ∧ result.2.2.1.shape = [testCount, 28, 28] ∧ result.2.2.2.shape = [testCount]
    behavior := { file := "src/run_experiment.py", function := "load_dataset", inputs := [] } }

/-- 画像の値を divisor で割り、1 件を 784 個の値に並べる。 -/
noncomputable def preprocessSpec : Specification :=
  { Configuration := PreprocessConfiguration
    configuration := { divisor := 255, convertType := Library.numpy.ndarray.astype, reshape := Library.numpy.ndarray.reshape }
    Input := NdArray UInt8
    Output := NdArray Float32
    inputRange := fun _ images => ∃ count, images.shape = [count, 28, 28]
    outputRange := fun _ result => (∃ count, result.shape = [count, 784]) ∧ ∀ value ∈ result.values, 0 ≤ value ∧ value ≤ 1
    behavior := { file := "src/run_experiment.py", function := "preprocess_images", inputs := ["images"] } }

/-- 層を並べたモデルを作り、重みとバイアスを、乱数生成器 generator から引く。 -/
noncomputable def initializeSpec : Specification :=
  { Configuration := InitializeConfiguration
    configuration := { layers := [Library.torch.nn.Linear 784 512, Library.torch.nn.ReLU, Library.torch.nn.Linear 512 10], drawUniform := Library.torch.nn.init.uniform_ }
    Input := Library.torch.Generator
    Output := Model
    inputRange := fun _ _ => True
    outputRange := fun _ _ => True
    behavior := { file := "src/run_experiment.py", function := "initialize_model", inputs := ["generator"] } }

/-- モデルを、データの並びの順のミニバッチで、epochs 回学習する。 -/
noncomputable def trainSpec : Specification :=
  { Configuration := TrainConfiguration
    configuration := { optimizer := Library.torch.optim.Adam, lossFunction := Library.torch.nn.CrossEntropyLoss, gradient := Library.torch.Tensor.backward, toTensor := Library.torch.from_numpy, epochs := 5, batchSize := 100, learningRate := 1 / 1000 }
    Input := Model × NdArray Float32 × NdArray UInt8
    Output := Model
    inputRange := fun _ (_, features, labels) => ∃ count, features.shape = [count, 784] ∧ labels.shape = [count]
    outputRange := fun _ _ => True
    behavior := { file := "src/run_experiment.py", function := "train_model", inputs := ["model", "features", "labels"] } }

/-- モデルの出力がいちばん大きいクラスを、1 件ごとに返す。 -/
noncomputable def predictSpec : Specification :=
  { Configuration := PredictConfiguration
    configuration := { toTensor := Library.torch.from_numpy, evaluationMode := Library.torch.nn.Module.eval, withoutGradient := Library.torch.no_grad, largestIndex := Library.torch.argmax }
    Input := Model × NdArray Float32
    Output := NdArray Int64
    inputRange := fun _ (_, features) => ∃ count, features.shape = [count, 784]
    outputRange := fun _ result => (∃ count, result.shape = [count]) ∧ ∀ value ∈ result.values, 0 ≤ value ∧ value ≤ 9
    behavior := { file := "src/run_experiment.py", function := "predict_labels", inputs := ["model", "features"] } }

/-- 予測したラベルが正解のラベルと等しい件の割合を返す。 -/
noncomputable def metricSpec : Specification :=
  { Configuration := MetricConfiguration
    configuration := { mean := Library.numpy.mean }
    Input := NdArray Int64 × NdArray UInt8
    Output := Float
    inputRange := fun _ (predictedLabels, trueLabels) => predictedLabels.shape = trueLabels.shape
    outputRange := fun _ result => 0 ≤ result ∧ result ≤ 1
    behavior := { file := "src/run_experiment.py", function := "compute_accuracy", inputs := ["predicted_labels", "true_labels"] } }

end Specifications

/-! ## 宣言する値 -/

/-- データセット mnist の URL（未定）。 -/
opaque mnistLocation : String

/-- データセット mnist。 -/
def mnist : DeclaredDataset :=
  { name := "mnist"
    location := mnistLocation
    checksum := "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
    fields := [
      { name := "x_test", type := "uint8", count := 10000, shape := [28, 28] },
      { name := "x_train", type := "uint8", count := 60000, shape := [28, 28] },
      { name := "y_test", type := "uint8", count := 10000, shape := [] },
      { name := "y_train", type := "uint8", count := 60000, shape := [] } ] }

/-- 読み込み。 -/
def loading : DeclaredLoad :=
  { function := { name := "run_experiment.load_dataset", specification := "loadSpec", settings := [("path", "\"data/mnist.npz\"")] }
    callCount := .exactly 1
    features := ["x_train", "x_test"]
    targets := ["y_train", "y_test"]
    answerFile := none
    evaluationFunctions := ["run_experiment.compute_accuracy"]
    testData := { locations := [mnist.location], rowHashes := [] } }

/-- 前処理。 -/
def preprocessing : DeclaredPreprocess :=
  { function := { name := "run_experiment.preprocess_images", specification := "preprocessSpec", settings := [("divisor", "255")] }
    callCount := .exactly 2
    seed := none
    generator := none }

/-- 初期化。 -/
def initialization : DeclaredInitialize :=
  { function := { name := "run_experiment.initialize_model", specification := "initializeSpec", settings := [] }
    layers := [{ kind := "Linear", size := [784, 512] }, { kind := "ReLU", size := [] }, { kind := "Linear", size := [512, 10] }]
    seed := some 0
    generator := some "torch._C.Generator" }

/-- 学習。 -/
def training : DeclaredTraining :=
  { function := { name := "run_experiment.train_model", specification := "trainSpec", settings := [] }
    epochFunction := "run_experiment.train_epoch"
    seed := none
    generator := none }

/-- 学習の設定値。 -/
def trainingSettings : DeclaredTrainingSettings :=
  { settings := [("epochs", "5"), ("batch_size", "100"), ("learning_rate", "0.001")]
    epochs := .exactly 5
    ranges := none }

/-- 推論。 -/
def inference : DeclaredInference :=
  { function := { name := "run_experiment.predict_labels", specification := "predictSpec", settings := [] }
    mode := "eval"
    targets := ["y_train", "y_test"]
    seed := none
    generator := none }

/-- 評価指標（正解率）の計算。 -/
def evaluation : DeclaredEvaluate :=
  { function := { name := "run_experiment.compute_accuracy", specification := "metricSpec", settings := [] }
    failedValue := 0
    output := "accuracy"
    flagOutput := "accuracy_computed"
    outputFile := "results/metrics.json"
    outputWriters := ["run_experiment.write_metrics"] }

/-- 閾値。 -/
def threshold : ℚ := 97 / 100

/-! ## 記録から取る値 -/

/-- 関数 name の呼び出しの戻り値を、呼び出しの順に並べたもの。 -/
def returnedBy (record : Record) (name : String) : List ObservedValue := (record.callsOf name).flatMap (·.returned)

/-- ダウンロードしたファイルの 1 番目。 -/
def mnistFile (record : Record) : ObservedDatasetFile := record.datasetDownloads.headD default

/-- 読み込みの関数の戻り値（訓練の画像、訓練のラベル、テストの画像、テストのラベルの順）。 -/
def loaded (record : Record) : List ObservedValue := returnedBy record loading.function.name

/-- 訓練の画像（読み込みの関数の戻り値の 1 番目）。 -/
def trainImages (record : Record) : List ObservedValue := (loaded record).take 1

/-- 訓練のラベル（読み込みの関数の戻り値の 2 番目）。 -/
def trainLabels (record : Record) : List ObservedValue := ((loaded record).drop 1).take 1

/-- テストの画像（読み込みの関数の戻り値の 3 番目）。 -/
def testImages (record : Record) : List ObservedValue := ((loaded record).drop 2).take 1

/-- テストのラベル（読み込みの関数の戻り値の 4 番目）。 -/
def testLabels (record : Record) : List ObservedValue := ((loaded record).drop 3).take 1

/-- 前処理した訓練の画像（前処理の関数の戻り値の 1 番目）。 -/
def trainFeatures (record : Record) : List ObservedValue := (returnedBy record preprocessing.function.name).take 1

/-- 前処理したテストの画像（前処理の関数の戻り値の 2 番目）。 -/
def testFeatures (record : Record) : List ObservedValue := ((returnedBy record preprocessing.function.name).drop 1).take 1

/-- 初期化したモデル（初期化の関数の戻り値）。 -/
def initialModel (record : Record) : List ObservedValue := returnedBy record initialization.function.name

/-- 学習したモデル（学習の関数の戻り値）。 -/
def trainedModel (record : Record) : List ObservedValue := returnedBy record training.function.name

/-- 予測値（推論の関数の戻り値）。 -/
def predictions (record : Record) : List ObservedValue := returnedBy record inference.function.name

/-- 正解率（評価指標の関数の戻り値）。 -/
def accuracy (record : Record) : List ObservedValue := returnedBy record evaluation.function.name

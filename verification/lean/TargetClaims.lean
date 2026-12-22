import Declarations

open MlReliabilityConditions

/-- データセット mnist をダウンロードし、ファイル mnistFile record を得る。 -/
def C1 (record : Record) : Prop := DownloadsDataset record mnist (mnistFile record)

/-- ファイル mnistFile record を、関数 loading で読み込み、データセット loaded record を得る。 -/
def C2 (record : Record) : Prop := LoadsDataset record [mnistFile record] loading [loaded record]

/-- データセット trainImages record と testImages record を、統計量を使わず、関数 preprocessing で前処理し、データセット trainFeatures record と testFeatures record を得る。 -/
def C3 (record : Record) : Prop :=
  Preprocesses record [trainImages record, testImages record] [[], []] preprocessing [trainFeatures record, testFeatures record]

/-- 関数 initialization でモデルを初期化し、モデル initialModel record を得る（重みは読まない）。 -/
def C4 (record : Record) : Prop := InitializesModel record initialization [none] (initialModel record)

/-- モデル initialModel record を、データ trainFeatures record と trainLabels record で、関数 training（設定値 trainingSettings）で学習し、モデル trainedModel record を得る。 -/
def C5 (record : Record) : Prop :=
  Trains record (initialModel record) [trainFeatures record ++ trainLabels record] training trainingSettings (trainedModel record)

/-- モデル trainedModel record で、データ testFeatures record を、関数 inference で推論し、予測値 predictions record を得る。 -/
def C6 (record : Record) : Prop := Infers record (trainedModel record) [testFeatures record] inference [predictions record]

/-- 予測値 predictions record と正解 testLabels record から、関数 evaluation で評価指標を計算し、値 accuracy record を得る。 -/
def C7 (record : Record) : Prop := ComputesMetric record (predictions record) (testLabels record) evaluation (accuracy record)

/-- accuracy record の値の数は、1 と一致する。 -/
def T1 (record : Record) : Prop := Matches (accuracy record).length 1

/-- accuracy record のどの値でも、数の値は、none と一致しない。 -/
def T2 (record : Record) : Prop := ∀ v ∈ accuracy record, ¬ OptionMatches v.number none

/-- accuracy record のどの値でも、数の値があれば、threshold は、その数の値未満である。 -/
def T3 (record : Record) : Prop := ∀ v ∈ accuracy record, ∀ x ∈ v.number.toList, LessThan threshold x

/-- C1 かつ C2 かつ C3 かつ C4 かつ C5 かつ C6 かつ C7 かつ T1 かつ T2 かつ T3。 -/
def T0 (record : Record) : Prop :=
  C1 record ∧ C2 record ∧ C3 record ∧ C4 record ∧ C5 record ∧ C6 record ∧ C7 record ∧ T1 record ∧ T2 record ∧ T3 record

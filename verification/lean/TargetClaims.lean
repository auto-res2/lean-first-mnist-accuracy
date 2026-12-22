import Declarations

open MlReliabilityConditions

def C1 (record : Record) : Prop := DownloadsDataset record mnist (mnistFile record)

def C2 (record : Record) : Prop := LoadsDataset record [mnistFile record] loading [loaded record]

def C3 (record : Record) : Prop :=
  Preprocesses record [trainImages record, testImages record] [[], []] preprocessing [trainFeatures record, testFeatures record]

def C4 (record : Record) : Prop := InitializesModel record initialization [none] (initialModel record)

def C5 (record : Record) : Prop :=
  Trains record (initialModel record) [trainFeatures record ++ trainLabels record] training trainingSettings (trainedModel record)

def C6 (record : Record) : Prop := Infers record (trainedModel record) [testFeatures record] inference [predictions record]

def C7 (record : Record) : Prop := ComputesMetric record (predictions record) (testLabels record) evaluation (accuracy record)

def T1 (record : Record) : Prop := Matches (accuracy record).length 1

def T2 (record : Record) : Prop := ∀ v ∈ accuracy record, ¬ OptionMatches v.number none

def T3 (record : Record) : Prop := ∀ v ∈ accuracy record, ∀ x ∈ v.number.toList, LessThan threshold x

def T0 (record : Record) : Prop :=
  C1 record ∧ C2 record ∧ C3 record ∧ C4 record ∧ C5 record ∧ C6 record ∧ C7 record ∧ T1 record ∧ T2 record ∧ T3 record

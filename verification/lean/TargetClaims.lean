import Declarations

open MlReliabilityConditions

def c1 (record : Record) : Prop := C_DownloadsDataset record mnist (mnistFile record)

def c2 (record : Record) : Prop := C_LoadsDataset record [mnistFile record] loading [loaded record]

def c3 (record : Record) : Prop :=
  C_Preprocesses record [trainImages record, testImages record] [[], []] preprocessing [trainFeatures record, testFeatures record]

def c4 (record : Record) : Prop := C_InitializesModel record initialization [none] (initialModel record)

def c5 (record : Record) : Prop :=
  C_Trains record (initialModel record) [trainFeatures record ++ trainLabels record] training trainingSettings (trainedModel record)

def c6 (record : Record) : Prop := C_Infers record (trainedModel record) [testFeatures record] inference [predictions record]

def c7 (record : Record) : Prop := C_ComputesMetric record (predictions record) (testLabels record) evaluation (accuracy record)

def T1 (record : Record) : Prop := B_Matches (accuracy record).length 1

def T2 (record : Record) : Prop := ∀ v ∈ accuracy record, ¬ OptionMatches v.number none

def T3 (record : Record) : Prop := ∀ v ∈ accuracy record, ∀ x ∈ v.number.toList, B_LessThan threshold x

def T0 (record : Record) : Prop :=
  c1 record ∧ c2 record ∧ c3 record ∧ c4 record ∧ c5 record ∧ c6 record ∧ c7 record ∧ T1 record ∧ T2 record ∧ T3 record

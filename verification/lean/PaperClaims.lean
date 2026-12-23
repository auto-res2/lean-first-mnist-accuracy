import Declarations

open MlReliabilityConditions

def judgedTargetClaims : JudgedTargetClaims :=
  { commit := "4b16107e574d023d59918941894d39647e66c448" }

def paper : DeclaredPaper :=
  { source := "paper/main.tex"
    mainClaim := "T0" }

def c1 (record : Record) : Prop := C_WritesPaper record judgedTargetClaims paper

def TP (record : Record) : Prop := c1 record

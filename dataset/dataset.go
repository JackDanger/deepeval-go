// Package dataset provides EvaluationDataset for batch test case management.
package dataset

import (
	"github.com/jackdanger/deepeval-go/testcase"
)

// EvaluationDataset holds a collection of test cases for bulk evaluation.
type EvaluationDataset struct {
	TestCases []*testcase.LLMTestCase
	Goldens   []testcase.Golden
	Alias     string // optional name for this dataset
}

// New creates an empty dataset.
func New(alias string) *EvaluationDataset {
	return &EvaluationDataset{Alias: alias}
}

// Add appends a test case to the dataset.
func (d *EvaluationDataset) Add(tc *testcase.LLMTestCase) {
	d.TestCases = append(d.TestCases, tc)
}

// AddGolden appends a golden example to the dataset.
func (d *EvaluationDataset) AddGolden(g testcase.Golden) {
	d.Goldens = append(d.Goldens, g)
}

// Len returns the number of test cases in the dataset.
func (d *EvaluationDataset) Len() int {
	return len(d.TestCases)
}

// GoldenToTestCases converts all Goldens to LLMTestCases.
// The actual_output field is left empty for you to fill by running your LLM.
func (d *EvaluationDataset) GoldenToTestCases() []*testcase.LLMTestCase {
	tcs := make([]*testcase.LLMTestCase, len(d.Goldens))
	for i, g := range d.Goldens {
		tcs[i] = &testcase.LLMTestCase{
			Input:              g.Input,
			ExpectedOutput:     g.ExpectedOutput,
			Context:            g.Context,
			RetrievalContext:   g.RetrievalContext,
			AdditionalMetadata: g.AdditionalMetadata,
		}
	}
	return tcs
}

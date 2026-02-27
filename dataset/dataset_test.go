package dataset_test

import (
	"testing"

	"github.com/jackdanger/deepeval-go/dataset"
	"github.com/jackdanger/deepeval-go/testcase"
)

func TestAddAndLen(t *testing.T) {
	ds := dataset.New("my-dataset")
	if ds.Len() != 0 {
		t.Fatalf("expected empty dataset")
	}

	ds.Add(&testcase.LLMTestCase{Input: "q1", ActualOutput: "a1"})
	ds.Add(&testcase.LLMTestCase{Input: "q2", ActualOutput: "a2"})

	if ds.Len() != 2 {
		t.Errorf("Len = %d, want 2", ds.Len())
	}
}

func TestGoldenToTestCases(t *testing.T) {
	ds := dataset.New("golden-set")
	ds.AddGolden(testcase.Golden{
		Input:          "What is 2+2?",
		ExpectedOutput: "4",
		Context:        []string{"math basics"},
	})
	ds.AddGolden(testcase.Golden{
		Input:          "Capital of France?",
		ExpectedOutput: "Paris",
	})

	tcs := ds.GoldenToTestCases()
	if len(tcs) != 2 {
		t.Fatalf("expected 2 test cases, got %d", len(tcs))
	}

	if tcs[0].Input != "What is 2+2?" {
		t.Errorf("Input = %q", tcs[0].Input)
	}
	if tcs[0].ExpectedOutput != "4" {
		t.Errorf("ExpectedOutput = %q", tcs[0].ExpectedOutput)
	}
	if tcs[0].ActualOutput != "" {
		t.Errorf("ActualOutput should be empty, got %q", tcs[0].ActualOutput)
	}
	if len(tcs[0].Context) != 1 {
		t.Errorf("Context len = %d", len(tcs[0].Context))
	}
}
